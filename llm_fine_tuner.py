import platform, shutil
from datetime import datetime
import orjson, aiofiles, os, json
import polars as pl
import matplotlib.pyplot as plt
from transformers import (
    AutoTokenizer,
    Trainer,
    TrainingArguments,
    DataCollatorForLanguageModeling,
    BitsAndBytesConfig
)
from transformers.trainer_utils import get_last_checkpoint
from peft import LoraConfig, get_peft_model, TaskType
from sklearn.metrics import accuracy_score, f1_score
from datasets import Dataset
from huggingface_hub import HfApi, HfFolder, upload_folder
from huggingface_hub.utils import RepositoryNotFoundError
from torch.utils.data import Dataset, DataLoader
import numpy as np

class PolarsDataset(Dataset):

    def __init__(self, df: pl.DataFrame):
        self.input_ids = torch.from_numpy(np.stack(df["input_ids"].to_numpy()))
        self.attention_mask = torch.from_numpy(np.stack(df["attention_mask"].to_numpy()))
        self.labels = torch.from_numpy(np.stack(df["labels"].to_numpy()))

    def __len__(self):
        return len(self.input_ids)

    def __getitem__(self, idx: int):
        # Just a tensor slice. No new allocations, no Python dict overhead.
        return {
            "input_ids": self.input_ids[idx],
            "attention_mask": self.attention_mask[idx],
            "labels": self.labels[idx],
        }


# ===========================
#      Rotary Embeddings
# ===========================


class HFRepoManager:

    def __init__(self, hf_token: str):
        self.api = HfApi()
        self.token = hf_token
        HfFolder.save_token(hf_token)

    def ensure_repo(self, repo_name: str, private: bool = True, org: str = None):
        """
        Ensures repo exists. If not, creates it.
        repo_name: name only, NOT username/repo.
        org: if pushing to an organization.
        """

        # Full path
        if org:
            repo_id = f"{org}/{repo_name}"
        else:
            # auto get username from token
            user = self.api.whoami(self.token)["name"]
            repo_id = f"{user}/{repo_name}"

        # Check if repo exists
        try:
            self.api.repo_info(repo_id)
            print(f"📁 Repo already exists: {repo_id}")
            return repo_id

        except RepositoryNotFoundError:
            print(f"🆕 Creating new HF repo: {repo_id}")
            self.api.create_repo(
                name=repo_name,
                private=private,
                exist_ok=True,
                repo_type="model",
                token=self.token,
                organization=org
            )
            print(f"✅ Repo Created Successfully: {repo_id}")
            return repo_id


def clean_dataframe(df: pl.DataFrame) -> pl.DataFrame:
    """
    Cleans Polars DataFrame:
    - Flattens and strips text in key columns
    - Removes empty or null rows
    """
    # Drop empty or null content
    df = df.filter(pl.col("content").is_not_null() & (pl.col("content").str.len_chars() > 0))
    return df

def to_hf_dataset(df: pl.DataFrame, split_ratio=0.1):
    """
    Converts Polars DataFrame to Hugging Face Dataset
    with optional random train/test split.
    """
    # Convert to pandas because HF datasets expects pandas or Arrow
    pdf = df.to_pandas()

    ds = Dataset.from_pandas(pdf)
    if "label" in pdf.columns:
        ds = ds.class_encode_column("text")

    ds = ds.train_test_split(test_size=split_ratio)
    return ds


import torch
import asyncio


tokenizer = AutoTokenizer.from_pretrained("microsoft/deberta-base", add_token_type_ids=False)


async def tokenize_batch(df_batch: pl.DataFrame) -> pl.DataFrame:
    """Tokenizes a batch asynchronously with Polars support and low CPU usage."""

    def sync_encode():
        # Polars columns -> Python list
        texts = df_batch["text"].to_list()
        encoded_f = tokenizer(
            texts,
            padding=True,
            truncation=True,
            max_length=128,
            return_tensors="pt"  # ✅ NumPy instead of PyTorch to save memory
        )
        return encoded_f

    encoded = await asyncio.to_thread(sync_encode)

    # Get input IDs and the padding token ID
    input_ids_list = [x.tolist() for x in encoded["input_ids"]]
    # The global tokenizer object is used here (line 299)
    pad_id = tokenizer.pad_token_id

    # --- FIX: Create Labels with -100 Masking ---
    # 1. Labels are a clone of input_ids for Causal Language Modeling.
    # 2. We set padding tokens (pad_id) to -100 so the loss function ignores them.
    labels_list = [
        [token if token != pad_id else -100 for token in sequence]
        for sequence in input_ids_list
    ]
    # ---------------------------------------------

    # Convert to Polars DataFrame directly (fast, no copies)
    encoded_df = pl.DataFrame({
        "input_ids": input_ids_list,
        "attention_mask": [x.tolist() for x in encoded["attention_mask"]],
        "labels": labels_list,  # <--- ADDED THE LABELS COLUMN
    })

    return encoded_df


async def tokenize_async(df: pl.DataFrame, batch_size: int = 256) -> pl.DataFrame:
    """Async tokenization for Polars DataFrame (memory-safe, CPU-light)."""

    # Create text column efficiently using Polars string ops
    df = df.with_columns(pl.col("content").cast(pl.Utf8).alias("text"))

    total_rows = df.height
    tasks = []

    # Create lightweight async batches
    for i in range(0, total_rows, batch_size):
        part = df.slice(i, batch_size)
        tasks.append(tokenize_batch(part))

    print(f"🚀 Launching {len(tasks)} async tokenization batches...")

    # Run all batches concurrently, respecting async limits
    results = await asyncio.gather(*tasks)

    # Concatenate all batches efficiently in Polars
    tokenized_df = pl.concat(results, how="vertical")

    # Combine with original df (drop text to save memory)
    final_df = df.drop("text").hstack(tokenized_df)
    print(final_df.columns,"FINAL DF")
    return final_df


async def get_data(parser_func) -> pl.DataFrame:
    """Loads Neurodoc JSON output asynchronously and converts it to a Polars DataFrame."""

    # ✅ Asynchronous file read (binary, zero-copy)
    async with aiofiles.open("output.json", mode="rb") as f:
        data = orjson.loads(await f.read())
    if not data:
        print("⚠️ No data found in output.json")
        return pl.DataFrame()
    # ✅ Run your parser (recursively flattens JSON)
    results = []
    for d in data:
        results.append(parser_func(d))

    # ✅ Handle empty case early
    if not all(results):
        print("⚠️ parse_os_doc returned no rows")
        return pl.DataFrame()
    # ✅ Convert to Polars DataFrame (faster than pd.DataFrame)
    df = pl.DataFrame(results)
    # ✅ Clean 'content' column safely using Polars expression (vectorized)
    df = df.explode("content")
    df = df.with_columns([
        pl.col("content")
        .cast(pl.Utf8)
        .str.strip_chars()
        .alias("content")
    ])
    print(f"✅ Loaded Polars DataFrame with {df.height} rows and {df.width} columns")
    print("Columns:", df.columns)
    return df


class UltraFineTuner:

    def __init__(self, config):
        self.config = config
        self.val_dataset = None
        self.trainer = None
        self.train_dataset = None
        print("⚡ Ultra FineTuner initialized!")
        self.model_name = config[0].get("model_name")
        hf_token = config[3].get("hf_token")
        self.api = HfApi(token=hf_token)
        HfFolder.save_token(hf_token)
        bnb_config = None
        self.tokenizer = AutoTokenizer.from_pretrained(self.model_name)
        use_q = config[1].get("quantisation")
        if use_q == "4bit":
            bnb_config = BitsAndBytesConfig(load_in_4bit=True)
        elif use_q == "8bit":
            bnb_config = BitsAndBytesConfig(load_in_8bit=True)
        self.tokenizer.pad_token = self.tokenizer.eos_token
        self.model = AutoModelForCausalLM.from_pretrained(
            self.model_name,
            torch_dtype=torch.float16,
            quantization_config=bnb_config,
            device_map="auto"
        )
        r = config[2].get("lora rank")
        alpha = config[2].get("lora alpha")
        dropout = config[2].get("lora dropout")
        self.lora_cfg = LoraConfig(
            r=r,
            lora_alpha=alpha,
            target_modules=["q_proj", "v_proj"],
            lora_dropout=dropout,
            bias="none",
            task_type=TaskType.CAUSAL_LM,
        )

    # ------------------ LORA SETUP ------------------
    def enable_lora(self):
        print("Configuring LoRA...")
        self.model = get_peft_model(self.model, self.lora_cfg)
        self.model.gradient_checkpointing_enable()
        print("✅ LoRA attached & Gradient Checkpointing enabled")

    # ------------------ TOKENIZED DATASETS ------------------
    def set_datasets(self, train_ds, val_ds):
        self.train_dataset = train_ds
        self.val_dataset = val_ds
        print(f"✅ Dataset Loaded: Train={len(train_ds)} | Val={len(val_ds)}")

    # ------------------ METRICS ------------------
    @staticmethod
    def compute_metrics(eval_predict):
        logits, labels = eval_predict

        predictions = logits.argmax(-1)
        return {
            "accuracy": accuracy_score(labels, predictions),
            "f1": f1_score(labels, predictions, average="weighted")
        }

    # ------------------ TRAINING ------------------
    async def train(self):
        # Ask hyperparams
        batch = self.config[1].get("batch size")
        epochs = self.config[1].get("epochs")
        lr = self.config[1].get("lr")
        grad_acc = self.config[1].get("Gradient Accumulation Steps")
        log_steps = self.config[1].get("batch size")("Logging Steps")
        ds_choice = self.config[1].get("deep speed")
        ds_config = None
        if ds_choice == "y":
            ds_config = "./ds_config.json"  # Save below

            # Create ZeRO-3 config_f on the fly
            ds_zero3 = {
                "zero_optimization": {"stage": 3},
                "train_batch_size": batch * grad_acc,
                "bf16": {"enabled": True},
                "fp16": {"enabled": False}
            }
            with open(ds_config, "w") as f:
                json.dump(ds_zero3, f, indent=2)
            print("✅ DeepSpeed ZeRO-3 Enabled")

        resume_checkpoint = None
        if os.path.exists("./outputs"):
            last_ckpt = get_last_checkpoint("./outputs")
            if last_ckpt:
                print(f"🔍 Found checkpoint: {last_ckpt}")
                if input("Resume training? [y/n]: ").lower() == "y":
                    resume_checkpoint = last_ckpt

        args = TrainingArguments(
            output_dir="./outputs",
            per_device_train_batch_size=batch,
            gradient_accumulation_steps=grad_acc,
            num_train_epochs=epochs,
            learning_rate=lr,
            logging_steps=log_steps,
            eval_strategy="epoch",
            save_strategy="epoch",
            load_best_model_at_end=True,
            metric_for_best_model="accuracy",
            report_to="none",
            fp16=True,
            deepspeed=ds_config,
        )

        trainer = Trainer(
            model=self.model,
            tokenizer=self.tokenizer,
            args=args,
            train_dataset=self.train_dataset,
            eval_dataset=self.val_dataset,
            data_collator=DataCollatorForLanguageModeling(self.tokenizer, mlm=False),
            compute_metrics=self.compute_metrics,
        )

        trainer.train(resume_from_checkpoint=resume_checkpoint)
        self.trainer = trainer
        print("✅ Training complete!")
        if self.config[3].get("push_to_hf"):
            await self.export_to_hf(self.model_name, epochs, lr, grad_acc,
                                    repo_id=self.config[3].get("repo_id"),
                                    private=self.config[3].get("private"),
                                    version=self.config[3].get("version")
                                    )
        return self.model

    # ------------------ PLOTS ------------------
    def plot_curves(self):
        logs = self.trainer.state.log_history
        train_loss = [x["loss"] for x in logs if "loss" in x]
        eval_loss = [x["eval_loss"] for x in logs if "eval_loss" in x]
        eval_acc = [x["eval_accuracy"] for x in logs if "eval_accuracy" in x]

        plt.figure(figsize=(12, 5))

        plt.subplot(1, 2, 1)
        plt.plot(train_loss)
        plt.title("Training Loss")

        plt.subplot(1, 2, 2)
        plt.plot(eval_loss, label="Val Loss")
        plt.plot(eval_acc, label="Val Accuracy")
        plt.legend()
        plt.title("Validation Metrics")

        plt.show()
        print("📊 Curves plotted!")

    async def export_to_hf(
            self,
            model_name, epochs, lr, grad_acc,
            repo_id, version,
            private: bool = False,
    ):
        print(f"\n🚀 Starting export to HuggingFace: {repo_id}")

        model = self.model
        tokenizer_f = self.tokenizer
        lora_adapter = model  # LoRA is merged into model in your setup

        # trainer must exist
        metrics = self.trainer.state.log_history[-1] if self.trainer else {}
        dataset_path = "./dataset.json"
        curve_image_path = "./curve.png"

        # -----------------------------
        # 1. Create repo (async wrapper)
        # -----------------------------
        try:
            await asyncio.to_thread(self.api.create_repo,
                                    repo_id, private=private, exist_ok=True
                                    )
            print("✓ Repo created / exists")
        except Exception as e:
            print("⚠ Repo creation failed:", e)

        # -----------------------------
        # 2. Create temporary folder
        # -----------------------------
        SAVE_DIR = f"./hf_export_{repo_id.replace('/', '_')}"
        os.makedirs(SAVE_DIR, exist_ok=True)
        print("✓ Export folder ready")

        # -----------------------------
        # 3. Save model (async)
        # -----------------------------
        await asyncio.to_thread(model.save_pretrained, f"{SAVE_DIR}/model")
        print("✓ Model saved")

        # -----------------------------
        # 4. Save tokenizer_f (async)
        # -----------------------------
        await asyncio.to_thread(tokenizer_f.save_pretrained, f"{SAVE_DIR}/tokenizer_f")
        print("✓ Tokenizer saved")

        # -----------------------------
        # 5. Save LoRA adapter
        # -----------------------------
        if lora_adapter:
            os.makedirs(f"{SAVE_DIR}/lora", exist_ok=True)
            await asyncio.to_thread(
                torch.save,
                lora_adapter.state_dict(),
                f"{SAVE_DIR}/lora/lora_adapter.bin"
            )
            print("✓ LoRA adapter saved")

        # -----------------------------
        # 6. Save metrics.json
        # -----------------------------
        async with aiofiles.open(f"{SAVE_DIR}/metrics.json", "w") as f:
            await f.write(json.dumps(metrics, indent=4))
        print("✓ metrics.json saved")

        # -----------------------------
        # 7. Save training curve
        # -----------------------------
        if os.path.exists(curve_image_path):
            os.makedirs(f"{SAVE_DIR}/images", exist_ok=True)
            await asyncio.to_thread(
                shutil.copyfile,
                curve_image_path,
                f"{SAVE_DIR}/images/curve.png"
            )
            print("✓ curve.png saved")

        # -----------------------------
        # 8. Save dataset
        # -----------------------------
        if os.path.exists(dataset_path):
            os.makedirs(f"{SAVE_DIR}/dataset", exist_ok=True)
            await asyncio.to_thread(
                shutil.copyfile,
                dataset_path,
                f"{SAVE_DIR}/dataset/data.json"
            )
            print("✓ dataset saved")

        # -----------------------------
        # 9. system_info.json
        # -----------------------------
        sys_info = {
            "os": platform.platform(),
            "python_version": platform.python_version(),
            "gpu_available": torch.cuda.is_available(),
            "gpu_name": torch.cuda.get_device_name(0) if torch.cuda.is_available() else None,
            "export_time": datetime.now(),
            "ultra fine tuner_version": "3.0",
        }

        async with aiofiles.open(f"{SAVE_DIR}/system_info.json", "w") as f:
            await f.write(json.dumps(sys_info, indent=4))
        print("✓ system_info.json created")

        # -----------------------------
        # 10. README.md
        # -----------------------------
        readme_template = f"""
    # 🧠 NeuroDoc Fine-Tuned Model: {{model_name}}

## 📌 Summary
This model was fine-tuned using the **NeuroDoc UltraFineTuner** on dataset **{{dataset_name}}**.

## ⚙️ Training Configuration
- Model: {{model_name}}
- Epochs: {{epochs}}
- Learning Rate: {{lr}}
- Gradient Accumulation: {{grad_acc}}
## 📊 Plots
Plots of training & validation metrics are included in this repo.
## 🚀 Usage
```python
from transformers import AutoModelForCausalLM, AutoTokenizer
model = AutoModelForCausalLM.from_pretrained("{{repo_id}}")
tokenizer = AutoTokenizer.from_pretrained("{{repo_id}}")
"""
        readme = readme_template.format(model_name, epochs, lr, grad_acc,
                                        repo_id, version)
        async with aiofiles.open(f"{SAVE_DIR}/README.md", "w") as f:
            await f.write(readme.strip())
        print("✓ README.md created")

        # -----------------------------
        # 11. Upload folder (async)
        # -----------------------------
        print("\n📤 Uploading to HF Hub...")
        await asyncio.to_thread(
            upload_folder,
            repo_id=repo_id,
            folder_path=SAVE_DIR,
            commit_message=f"UltraFineTuner export {version}",
        )
        print("✓ Upload complete!")

        # -----------------------------
        # 12. Tag version
        # -----------------------------
        try:
            await asyncio.to_thread(
                self.api.create_tag,
                repo_id,
                version,
                "main"
            )
            print(f"✓ Tag {version} created")
        except Exception as e:
            print("⚠ Tag creation failed:", e)

        print("\n🎉 Export finished successfully!")


def make_dataloader(df, batch_size=32, shuffle=True):
    dataset = PolarsDataset(df)
    return DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=shuffle,
        num_workers=os.cpu_count() // 2,  # Polars already optimized → no need
        pin_memory=True
    )


class NeurodocInference:

    def __init__(self):
        self.memory = []
        self.model = None
        self.tokenizer = None

    def load_summarizer(self, model_name: str):
        from transformers import AutoTokenizer, AutoModelForSeq2SeqLM

        self.tokenizer = AutoTokenizer.from_pretrained(model_name)
        self.model = AutoModelForSeq2SeqLM.from_pretrained(
            model_name,
            torch_dtype="auto",
            device_map="auto"
        )
        print(f"✅ Loaded summarizer: {model_name}")

    @staticmethod
    def init_memory():
        print("✅ Memory ready")

    def add_to_memory(self, user_msg, llm_msg):
        self.memory.append({
            "user": user_msg,
            "llm": llm_msg
        })

    def reflect_and_answer(self, query, n=3):
        answer = None

        for i in range(n):
            prompt = (
                f"User: {query}\n\n"
                f"Draft answer: {answer if answer else 'None'}\n"
                "Reflect on errors, missing clarity. Provide improved answer."
            )

            inputs = self.tokenizer(prompt, return_tensors="pt").to(self.model.device)
            output = self.model.generate(
                **inputs,
                max_new_tokens=128,
                do_sample=True,
                top_p=0.9,
                temperature=0.6
            )
            answer = self.tokenizer.decode(output[0], skip_special_tokens=True)
            print(f"[Pass {i + 1}/{n}] ✅")

        # store conversation
        self.add_to_memory(query, answer)
        return answer


from transformers import AutoModelForCausalLM
from fastapi import FastAPI
from pydantic import BaseModel
import uvicorn


class NeurodocDeploy:

    def __init__(self, model_dir="./neurodoc-llm", model_deploy=None):
        self.model_dir = model_dir
        self.app = FastAPI(title="Neurodoc Inference API")
        self.memory = []

        print(f"Loading model from {self.model_dir}...")
        self.tokenizer = tokenizer
        if model_deploy:
            self.model = model_deploy
        else:
            self.model = AutoModelForCausalLM.from_pretrained(
                model_dir,
                device_map="auto",
                torch_dtype=torch.float16)

        class ChatRequest(BaseModel):
            text: str

        @self.app.get("/")
        def home():
            return {"message": "Neurodoc API is running"}

        @self.app.get("/health")
        def health():
            return {"status": "ok"}

        @self.app.post("/generate")
        async def generate(req: ChatRequest):
            return await asyncio.to_thread(self._generate_sync, req.text)

        @self.app.post("/chat")
        def chat(req: ChatRequest):
            self.memory.append(req.text)
            context: str = "\n".join(self.memory[-10:])
            tokens = self.tokenizer(req.text + context, return_tensors="pt").to(self.model.device)
            tokens = {
                k: v.to(device="cuda" if torch.cuda.is_available() else "cpu")
                for k, v in tokens.items()
                if k in ["input_ids", "attention_mask"]
            }
            output = self.model.generate(**tokens, max_new_tokens=200)
            text = self.tokenizer.decode(output[0], skip_special_tokens=True)
            return {"response": text}

    def serve(self, host: str = "localhost", port: int = 8000):
        print(f"✅ Neurodoc deployment active at http://{host}:{port}")
        uvicorn.run(self.app, host=host, port=port)

    def _generate_sync(self, prompt):
        tokens = self.tokenizer(prompt, return_tensors="pt").to(self.model.device)
        tokens = {
            k: v.to(device="cuda" if torch.cuda.is_available() else "cpu")
            for k, v in tokens.items()
            if k in ["input_ids", "attention_mask"]
        }
        output = self.model.generate(**tokens, max_new_tokens=200)
        text = self.tokenizer.decode(output[0], skip_special_tokens=True)
        return {"response": text}



