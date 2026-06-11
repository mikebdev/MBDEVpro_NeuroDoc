
# NeuroDoc

**NeuroDoc** is a powerful, asynchronous Python tool designed to fetch, process, and summarize documentation for Python, scikit-learn, PyTorch, and TensorFlow. It leverages web scraping, natural language processing (NLP), and a modular core architecture to extract relevant information such as code snippets, tables, and summaries from official documentation websites. With a command-line interface (CLI), NeuroDoc supports single-core and multi-core processing for efficient handling of multiple topics and frameworks.

## Features

- **Multi-Core Architecture**: Supports four cores for fetching documentation:
  - Core 1: Python standard library and exceptions
  - Core 2: scikit-learn
  - Core 3: PyTorch
  - Core 4: TensorFlow
- **Asynchronous Processing**: Uses `asyncio` and `aiohttp` for efficient, concurrent web scraping and data processing.
- **Dynamic Tag Learning**: Automatically identifies informative HTML tags for targeted content extraction.
- **NLP Integration**: Employs `spacy` for text summarization and `symspellpy` for topic correction.
- **Flexible Command System**: Supports commands like `fetch`, `multicore`, `switch`, and `save` with flags for customization (e.g., `--code`, `--curious`, `--no-summary`).
- **Robust Logging**: Thread-safe logging with `QueueHandler` and `QueueListener` for debugging and monitoring.
- **Fallback Mechanisms**: Falls back to Playwright/Selenium for dynamic content when `aiohttp` fails.
- **Curious Mode**: Collects related URLs for further exploration, stored in `curious.jsonl`.
- **Task Management**: Save and execute tasks via `save tasks` and `do tasks` commands.

## Installation

### Prerequisites

- Python 3.8+
- System dependencies:
  - `spacy` model: `en_core_web_sm`
  - Playwright/Selenium for dynamic content fetching
  - SQLite for database operations

### Setup

1. **Clone the Repository**:
   ```bash
   git clone https://github.com/your-username/neurodoc.git
   cd neurodoc
   ```

2. **Install Dependencies**:
   Create a virtual environment and install required packages:
   ```bash
   python -m venv venv
   source venv/bin/activate  # On Windows: venv\Scripts\activate
   pip install -r requirements.txt
   ```

   Example `requirements.txt`:
   ```
   aiohttp
   aiofiles
   beautifulsoup4
   lxml
   orjson
   pandas
   spacy
   symspellpy
   rapidfuzz
   rich
   selenium
   playwright
   ```

3. **Install spaCy Model**:
   ```bash
   python -m spacy download en_core_web_sm
   ```

4. **Set Up Configuration**:
   Create a `config.json` file with necessary settings (e.g., logging file, task file, NLP settings). Example:
   ```json
   [
     {
       "logger name": "neurodoc",
       "logging file": "app.txt",
       "logging level": 20,
       "do logging": true,
       "tasks file name": "tasks.json",
       "nlp": "yes",
       "session commands": [],
       "neurodoc tasks": [],
       "nlp questions": []
     }
   ]
   ```

5. **Initialize Database**:
   Run the script to initialize the SQLite database:
   ```bash
   python neurodoc.py
   ```

## Usage

Run the script and interact via the command-line interface:

```bash
python neurodoc.py
```

### Commands

- **Start NeuroDoc**:
  ```bash
  NeuroDoc start
  ```
  Initializes the tool and prepares it for commands.

- **Switch Core**:
  ```bash
  NeuroDoc switch core <core_id>
  ```
  Switches to a specific core (1: Python, 2: scikit-learn, 3: PyTorch, 4: TensorFlow).

- **Fetch Documentation**:
  ```bash
  NeuroDoc fetch <topics> [--file] [--curious] [--code] [--no-summary]
  ```
  Fetches documentation for specified topics (e.g., `nn, optim, autograd`) using the active core. Flags:
  - `--file`: Save output to `output.json`.
  - `--curious`: Collect related URLs in `curious.jsonl`.
  - `--code`: Include code snippets in the output.
  - `--no-summary`: Skip NLP summarization.

- **Multi-Core Fetch**:
  ```bash
  NeuroDoc multicore(<core_ids>) fetch (<topics_core1>) (<topics_core2>) (<topics_core3>) (<topics_core4>) [--file] [--curious] [--code] [--no-summary]
  ```
  Fetches documentation across multiple cores concurrently. Example:
  ```bash
  NeuroDoc multicore(1,2,3) fetch (functools,heapq) (svm,ensemble) (nn,optim)
  ```

- **Save Tasks**:
  ```bash
  NeuroDoc save tasks
  ```
  Saves tasks to `curious.jsonl` for later execution.

- **Execute Saved Tasks**:
  ```bash
  NeuroDoc do tasks
  ```
  Runs tasks stored in the configured tasks file.

- **Run Tests**:
  ```bash
  NeuroDoc tests
  ```
  Executes the self-verification test suite.

- **URL Fetch**:
  ```bash
  NeuroDoc urlfetch
  ```
  Fetches content from URLs specified in the config file.

- **Create Session**:
  ```bash
  NeuroDoc create session
  ```
  Enters a session mode to fetch documentation for unsupported modules.

- **Quit**:
  ```bash
  Q
  ```
  Exits the CLI.

### Example

```bash
COMMAND OR TYPE 'Q' TO END: NeuroDoc switch core 3
✅ Switched to Core 3
COMMAND OR TYPE 'Q' TO END: NeuroDoc fetch nn,optim,autograd --file --code
Pretty printing complete.
COMMAND OR TYPE 'Q' TO END: Q
```

Output is saved to `output.json` (and `curious.jsonl` if `--curious` is used).

## Project Structure

```
neurodoc/
├── neurodoc.py         # Main script with core logic
├── config.json         # Configuration file
├── output.json         # Output file for fetched documentation
├── curious.jsonl       # URL collection for curious mode
├── app.txt            # Log file
├── modules.json        # Python module data
├── tasks.json          # Saved tasks
├── requirements.txt    # Dependencies
```

## Contributing

Contributions are welcome! To contribute:

1. Fork the repository.
2. Create a feature branch (`git checkout -b feature/your-feature`).
3. Commit changes (`git commit -m 'Add your feature'`).
4. Push to the branch (`git push origin feature/your-feature`).
5. Open a pull request.

Please include tests and update documentation for new features.

## Known Limitations

- **Command Parsing**: Regex-based parsing may fail for complex inputs. Consider using a CLI framework like `click`.
- **Security**: Lacks input sanitization and secure database handling. Use with trusted inputs only.
- **Documentation**: Limited inline comments and no external user guide beyond this README.
- **Performance**: CPU-bound NLP tasks (e.g., `spacy`) may slow down for large datasets.

## Future Improvements

- Add a caching layer (e.g., Redis) for fetched web content.
- Implement a more intuitive CLI or a web-based interface.
- Enhance security with input sanitization and secure file handling.
- Add comprehensive unit and integration tests.
- Provide detailed developer documentation and API references.


## Contact

For questions or feedback, please open an issue on the GitHub repository or contact [your-email@example.com].

---

This README provides a clear overview of NeuroDoc, its usage, and its structure, while addressing the project's strengths and limitations. Let me know if you want to refine any section or add specific details (e.g., more examples, a logo, or a deployment guide)!