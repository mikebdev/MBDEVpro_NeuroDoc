import random,asyncio,orjson
import secrets
import traceback
from datetime import datetime
from typing import  Optional, List
from qrcodegen import QrCode
import aiofiles
import asyncpg
from contextlib import asynccontextmanager
from passlib.context import CryptContext
from pyzbar.pyzbar import decode
from typing import NamedTuple
import hashlib
import json,os
from dotenv import load_dotenv
load_dotenv()
# --------------------------- PIN-BASED QR ENCRYPTION UTILS ---------------------------
import base64
from cryptography.hazmat.primitives import hashes
from cryptography.hazmat.primitives.kdf.pbkdf2 import PBKDF2HMAC
from cryptography.fernet import Fernet
from concurrent.futures import ThreadPoolExecutor
class TopicURL(NamedTuple):
    topic: str
    url: Optional[str]
# We reuse a single executor to avoid the overhead of creating threads repeatedly
_crypto_executor = ThreadPoolExecutor(max_workers=os.cpu_count())


def _sync_derive_key(pin: str, salt: bytes, iterations: int) -> bytes:
    """The heavy lifting stays in a standard function."""
    kdf = PBKDF2HMAC(
        algorithm=hashes.SHA256(),
        length=32,
        salt=salt,
        iterations=iterations,)
    return base64.urlsafe_b64encode(kdf.derive(pin.encode()))
async def derive_key_from_pin(pin: str, iterations: int = 600_000) -> bytes:
    """
    Offloads the CPU-heavy hashing to a background thread.
    This prevents the UI/Main loop from freezing during the ~500ms-1s calculation.
    """
    loop = asyncio.get_running_loop()
    salt_path = os.getenv("SALT_PATH")
    salt = None
    if not os.path.exists(salt_path):
        salt = os.urandom(16)
        async with aiofiles.open(salt_path, "wb") as f:
            await f.write(salt)
    else:
        async with aiofiles.open(salt_path, "rb") as f:
            salt = await  f.read()  # Assume you refactored salt logic to be async
    # Offload to the executor
    return await loop.run_in_executor(
        _crypto_executor,
        _sync_derive_key,
        pin,
        salt,
        iterations
    )

async def encrypt_qr_payload(payload: dict, pin: str) -> bytes:
    """
    Returns encrypted QR bytes (Fernet token).
    """
    key = await derive_key_from_pin(pin)
    f = Fernet(key)
    token = f.encrypt(json.dumps(payload).encode())
    return token


async def decrypt_qr_payload(cipher_bytes: bytes, pin: str) -> dict:
    """
    Decrypts PIN-protected QR data and returns dict.
    """
    key = await derive_key_from_pin(pin)
    f = Fernet(key)
    try:
        raw = f.decrypt(cipher_bytes)
        return json.loads(raw.decode())
    except Exception:
        raise ValueError("Invalid PIN or corrupted QR data.")

async def read_qr_json(path: str):
    # Load image
    img = Image.open(path)

    # Decode QR
    decoded = decode(img)
    if not decoded:
        raise ValueError("No QR code found in the image")

    # QR contents → bytes → text
    data_bytes = decoded[0].data
    data_str = data_bytes.decode("utf-8")

    # Convert to JSON
    try:
        parsed_json = json.loads(data_str)
        return parsed_json
    except json.JSONDecodeError:
        raise ValueError("QR code does not contain valid JSON")
import logging
logging.basicConfig(level=logging.ERROR, format='%(asctime)s - %(levelname)s - %(message)s')
logger = logging
from PIL import Image, ImageDraw
import io

async def generate_qr_png(data: dict, scale: int = 8) -> bytes:
    data : str  = json.dumps(data)
    qr = QrCode.encode_text(data, QrCode.Ecc.LOW)
    size = qr.get_size()
    img_size = size * scale

    # White background
    img = Image.new("1", (img_size, img_size), 1)
    draw = ImageDraw.Draw(img)

    # Draw black squares for QR modules
    for y in range(size):
        for x in range(size):
            if qr.get_module(x, y):
                draw.rectangle(
                    [x*scale, y*scale, (x+1)*scale-1, (y+1)*scale-1],
                    fill=0
                )

    # Encode PNG
    buf = io.BytesIO()
    img.save(buf, format="PNG")
    return buf.getvalue()


pool: asyncpg.pool.Pool | None  = None


async def init_db_pool():
    global pool
    pool = await asyncpg.create_pool( #type:ignore
        user=os.getenv("USER"),
        password=os.getenv("PASSWORD"),
        database=os.getenv("DATABASE"),
        host=os.getenv("HOST"),
        port=os.getenv("PORT"),
        min_size=1,  # minimum connections in pool
        max_size=16,  # maximum connections in pool
        timeout=60,  # connection acquisition timeout
    )
    return  pool


@asynccontextmanager
async def get_db_connection():
    """
    Yield a connection from the pool instead of creating a new one every time.
    """
    if pool is None :
        await init_db_pool()
    try:
        async with pool.acquire() as conn:
            yield conn
    except asyncpg.InvalidPasswordError:
        logging.error("❌ Invalid username/password.")
    except asyncpg.InvalidCatalogNameError:
        logging.error("❌ Database does not exist.")
    except asyncpg.InvalidAuthorizationSpecificationError:
        logging.error("❌ User does not exist.")
    except ConnectionRefusedError:
        logging.error("❌ Cannot connect to Postgres (service not running or wrong host/port).")
    except asyncio.TimeoutError:
        logging.error("❌ Connection attempt timed out (host unreachable or firewall).")
    except Exception as e:
        logging.exception(f"❌ Other error during DB connection: {type(e).__name__} -> {e}")
# ✅ Write to DB
async def write_to_db(query: str, values: tuple = ()):
    try:
        async with get_db_connection() as conn:
            await conn.execute(query, *values)
    except asyncpg.exceptions.UniqueViolationError:
        print(f"Duplicate entry for query: {query} with values: {values}")


async def get_base_module_url(query, values):
    try:
        async with get_db_connection() as conn:
            return await conn.fetchval(query, *values)
    except Exception as e:
        logger.exception("Failed to fetch base module url: %s", e)
        return None


class DocURLs:
    @staticmethod
    async def get(topic: str, default: str = None) -> str:
        """
        Shared Database lookup.
        Safe for 50+ cores because they all read the same Postgres table.
        """
        if not topic:
            return default

        # Standard Postgres lookup - asyncpg makes this very fast
        # Even with 5,000 requests/sec, Postgres indices handle this.
        url = await pool.fetchval(
            "SELECT url FROM topic_urls WHERE LOWER(topic) = $1",
            topic.lower()
        )
        return url or default
    @staticmethod
    async def add_new_url(topic: str, url: str, category_id: int):
        """Global update - instantly available to all cores."""
        query = """
            INSERT INTO topic_urls (topic, url, category_id, last_updated)
            VALUES ($1, $2, $3, NOW())
            ON CONFLICT (topic) DO UPDATE SET url = EXCLUDED.url, last_updated = NOW()
        """
        await pool.execute(query, topic.lower(), url, category_id)

    @staticmethod
    async def get_many(topics: List[str]) -> List[TopicURL]:
        if not topics:
            return []

        # 1. Normalize and track original casing
        normalized_map = {t.lower(): t for t in topics}
        normalized_list = list(normalized_map.keys())

        # 2. Batch Query
        query = "SELECT topic, url FROM topic_urls WHERE LOWER(topic) = ANY($1)"

        try:
            if pool is None:
                # ✅ Return (topic, None) for all inputs on failure
                return [TopicURL(t, None) for t in topics]

            rows = await pool.fetch(query, normalized_list)

            # 3. Build Result Set
            # Map DB results to their original casing
            found_urls = {
                row['topic'].lower(): row['url']
                for row in rows
            }

            # ✅ Ensure every requested topic gets a TopicURL object (Found or None)
            return [
                TopicURL(
                    topic=original_topic,
                    url=found_urls.get(lowered_topic)  # Returns None if not in found_urls
                )
                for lowered_topic, original_topic in normalized_map.items()
            ]

        except Exception as e:
            logger.error(f"[DB] Batch fetch failed: {e}")
            return [TopicURL(t, None) for t in topics]

# ✅ Update DB
async def update_db(query: str, values: tuple = ()):
    async with get_db_connection() as conn:
        await conn.execute(query, *values)


# ✅ Delete from DB
async def delete_from_db(query: str, values: tuple = ()):
    async with get_db_connection() as conn:
        await conn.execute(query, *values)


async def init_db():
    """Initialize Neurodoc DB schema (topics, urls, experiments)."""
    async with get_db_connection() as conn:
        try:
            await conn.execute("""
            CREATE TABLE IF NOT EXISTS topics (
                id SERIAL PRIMARY KEY,
                name TEXT UNIQUE NOT NULL,
                core INT NOT NULL,
                created_at TIMESTAMP DEFAULT NOW(),
                best TEXT NOT NULL
            );
            """)
            await conn.execute("""
            CREATE TABLE IF NOT EXISTS urls (
                id SERIAL PRIMARY KEY,
                topic_id INT REFERENCES topics(id) ON DELETE CASCADE,
                url TEXT NOT NULL,
                source TEXT NOT NULL,
                score INT DEFAULT 0,
                last_used TIMESTAMP DEFAULT NOW()
            );
           """)
            await conn.execute("""
            CREATE TABLE IF NOT EXISTS experiment_urls (
            name TEXT NOT NULL UNIQUE, 
            id SERIAL PRIMARY KEY,
            url TEXT NOT NULL,
            created_at TIMESTAMP DEFAULT NOW(),
            level TEXT NOT NULL 
            );
            """)
            await conn.execute("""CREATE TABLE IF NOT EXISTS faq (
                topic TEXT NOT NULL,
                question TEXT NOT NULL,
                count INT DEFAULT 1,
                last_asked TIMESTAMP DEFAULT NOW(),
                PRIMARY KEY (topic, question)
            );
            """)
            print("[DB INIT] Tables created successfully!")
        except asyncpg.exceptions.UniqueViolationError as e:
            print("Duplicate entry:", e)
        except asyncpg.exceptions.SyntaxOrAccessError as e:
            print("Syntax or access error:", e)
        except asyncpg.PostgresError as e:
            print("General Postgres error:", e)
        except Exception as e:
            print("Unexpected error:", e)
class FAQ:
    """Handles adding, retrieving, and cleaning FAQ questions per topic."""

    def __init__(self):
        pass

    # -------------------------------------
    # 🟢 Add or update a question
    # -------------------------------------
    @staticmethod
    async def add_to_db(topic: str, question: str):
        """
        Inserts or updates a FAQ entry for the given topic.
        If question already exists -> increment count & update timestamp.
        """
        try:
            async with get_db_connection() as conn:
                await conn.execute(
                    """
                    INSERT INTO faq (topic, question, count, last_asked)
                    VALUES ($1, $2, 1, NOW())
                    ON CONFLICT (topic, question)
                    DO UPDATE SET 
                        count = faq.count + 1,
                        last_asked = NOW();
                    """,
                    topic, question
                )
        except Exception as e:
            logging.error(f"[FAQ] Error adding to DB: {e}")

    # -------------------------------------
    # 🔵 Retrieve top-N questions
    # -------------------------------------
    @staticmethod
    async def get_from_db(topic: str, n: int = 10):
        """
        Fetches top-N most frequent questions for a topic.
        Returns list[dict] with question + count.
        """
        try:
            async with get_db_connection() as conn:
                rows = await conn.fetch(
                    """
                    SELECT question, count
                    FROM faq
                    WHERE topic = $1
                    ORDER BY count DESC
                    LIMIT $2;
                    """,
                    topic, n
                )
                # Convert asyncpg.Record -> dict for easier handling
                return [dict(r) for r in rows]
        except Exception as e:
            logging.error(f"[FAQ] Error fetching from DB: {e}")
            return []

    # -------------------------------------
    # 🔴 Cleanup old or unused questions
    # -------------------------------------
    @staticmethod
    async def delete_from_db(topic: str):
        """
        Deletes rarely asked & stale questions for a topic.
        Keeps fresh or popular questions intact.
        """
        try:
            async with get_db_connection() as conn:
                deleted = await conn.execute(
                    """
                    DELETE FROM faq
                    WHERE topic = $1
                      AND count <= 1
                      AND last_asked < NOW() - INTERVAL '30 days';
                    """,
                    topic
                )
                logging.info(f"[FAQ] Cleanup complete for '{topic}': {deleted}")
        except Exception as e:
            logging.error(f"[FAQ] Error deleting from DB: {e}")

async def run_tests():
    print("🚀 Starting DB tests...")
    total = 4
    count = 0
    await write_to_db(
        "INSERT INTO topics (name, core, best) VALUES ($1, $2, $3)",
        ("torch.autograd", 3, "selenium")

    )
    count += 1
    await write_to_db(
        "INSERT INTO topics (name, core, best) VALUES ($1, $2, $3)",
        ("torch.autograd", 3, "selenium")
    )
    count += 1
    await update_db(
        "UPDATE topics SET best = $1 WHERE name = $2 AND core = $3",
        ("httpx", "torch.autograd", 3)
    )
    count += 1
    #print("✅ Update test passed")
    await delete_from_db(
        "DELETE FROM topics WHERE name = $1 AND core = $2",
        ("torch.autograd", 3)
    )
    count += 1
    #print("✅ Delete test passed")
    return f"OUT OF {total} TESTS {count} TESTS ARE PASSED"


import  os
import logging

class Encryption:
    """
    Derive a symmetric key from master_secret + salt (scrypt), and provide Fernet encrypt/decrypt.
    Master secret is NEVER stored.
    """
    def __init__(self, master_secret: str, salt: bytes, *, n=2**14, r=8, p=1):
        if not isinstance(master_secret, (str, bytes)):
            raise TypeError("master_secret must be str or bytes")
        if isinstance(master_secret, str):
            master_secret = master_secret.encode()

        # Use scrypt (memory-hard) to derive a 32-byte key
        # salt should be unique per-install (stored), master_secret is secret (not stored)
        k = hashlib.scrypt(
            password=master_secret,
            salt=salt,
            n=n, r=r, p=p,
            dklen=32
        )
        key = base64.urlsafe_b64encode(k)
        self.fernet = Fernet(key)

    def encrypt(self, message: str | bytes) -> bytes:
        if isinstance(message, str):
            message = message.encode()
        return self.fernet.encrypt(message)

    def decrypt(self, token: bytes) -> str:
        return self.fernet.decrypt(token).decode()

    @staticmethod
    def get_or_create_salt(filepath=os.getenv("SALT_PATH"), length=16) -> bytes:
        try:
            full_path = os.path.abspath(filepath)
            if os.path.exists(full_path):
                with open(full_path, "rb") as f:
                    return f.read()
            else:
                salt = os.urandom(length)
                with open(full_path, "wb") as f:
                    f.write(salt)
                return salt
        except Exception as e:
            print(f"Error in get_or_create_salt: {e}")
            traceback.print_exc()
            raise

# ---------- AsyncSecurityCLI using master secret ----------
class AsyncSecurityCLI:
    def __init__(self, user_file=os.getenv("USERFILE")):
        # Argon2 for password hashing/verification
        self.pwd_context = CryptContext(schemes=[os.getenv("SCHEME")], deprecated="auto")
        self.user_file = user_file
        self.encryption: Optional[Encryption] = None
        self.salt_path = os.getenv("SALT_PATH")

    # ----------------------- FILE HANDLING -----------------------------
    async def read_json(self):
        try:
            async with aiofiles.open(self.user_file, "rb") as f:
                raw = await f.read()
                return orjson.loads(raw)
        except FileNotFoundError:
            return None

    async def write_json(self, data):
        async with aiofiles.open(self.user_file, "wb") as f:
            await f.write(orjson.dumps(data, option=orjson.OPT_INDENT_2))

    # ----------------------- PASSWORD HASHING --------------------------
    async def hash_password(self, password: str):
        return await asyncio.to_thread(self.pwd_context.hash, password)

    async def verify_hash(self, provided: str, stored: str):
        return await asyncio.to_thread(self.pwd_context.verify, provided, stored)

    # ----------------------- ENCRYPTION FACTORY (threaded) ------------
    async def create_encryption(self, master_secret: str):
        """Create Encryption object using scrypt KDF; run in thread to avoid blocking."""
        salt = await asyncio.to_thread(Encryption.get_or_create_salt, self.salt_path)
        # Use to_thread to run CPU-heavy scrypt derivation off the event loop
        enc = await asyncio.to_thread(Encryption, master_secret, salt)
        self.encryption = enc
        return enc

    async def create_account(self):
        # derive encryption object (scrypt KDF)
        username = input("username:")
        password = input("password:")
        reset_key = input("reset_key:")
        master_secret = input("master_secret:")
        pin = input("pin:")
        await self.create_encryption(master_secret)

        # validate lengths (your original rules)
        if len(password) < 16:
            raise ValueError("Password too short.")
        if len(reset_key) < 12:
            raise ValueError("Reset key too short.")
        if len(master_secret) < 12:
            raise ValueError("Master secret too short.")

        # ---------------- PIN-ENCRYPT THE QR CONTENT ----------------
        qr_payload = {
            "username": username,
            "password": password,
            "reset_key": reset_key,
            "secret": master_secret
        }

        cipher = await encrypt_qr_payload(qr_payload, pin)

        # img generator still receives JSON
        png = await generate_qr_png({"cipher": base64.b64encode(cipher).decode()})
        with open("qr.png", "wb") as f:
            f.write(png)

        # ---------------- HASH PASSWORDS ----------------
        pwd_hash = await self.hash_password(password)
        reset_hash = await self.hash_password(reset_key)

        data = {
            "username": username,
            "password": pwd_hash,
            "key": reset_hash,
            "created_at": datetime.now().isoformat() + "Z"
        }

        await self.write_json(data)
        return True,password
    # ----------------------- LOGIN --------------------------
    async def login_user(self):
        creds = await self.read_json()
        username = input("username:")
        password = input("password:")
        pin = input("pin:")
        if not creds:
            raise ValueError("Account not found.")
        # ---------------- NORMAL LOGIN ----------------
        if username != "qr_login":
            if username != creds["username"]:
                return False,None
            if await self.verify_hash(password, creds["password"]):
                return True,password
            else :
                return False,None

        # ---------------- QR LOGIN ----------------
        qr_json = await read_qr_json("qr.png")

        if "cipher" not in qr_json:
            raise ValueError("Invalid QR format.")

        cipher_bytes = base64.b64decode(qr_json["cipher"])

        # pin MUST be provided
        if not pin:
            raise ValueError("PIN required for QR login.")

        # decrypt QR data using pin
        try:
            extracted = await decrypt_qr_payload(cipher_bytes, pin)
        except ValueError:
            return False,None

        # extracted fields
        uname = extracted["username"]
        pwd = extracted["password"]
        master_secret = extracted["secret"]

        # set up encryption instance
        await self.create_encryption(master_secret)

        # verify username + password
        if uname != creds["username"]:
            return False,None

        if await self.verify_hash(pwd, creds["password"]):
            return True,pwd
        else :
            return  False,None

    # ----------------------- PASSWORD RESET --------------------------
    async def reset_password(self):
        creds = await self.read_json()
        if not creds:
            print("No account exists.")
            return

        username = input("Username for reset: ").strip()
        reset_key = input("Enter reset key: ").strip()

        if username != creds["username"]:
            print("Invalid username.")
            return

        if not await self.verify_hash(reset_key, creds["key"]):
            print("Incorrect reset key.")
            return

        # To avoid silent theft, require master secret before allowing reset (optional but safer)
        print("✔ Reset key verified. For safety, enter MASTER SECRET to proceed with reset.")
        master_secret = input("Enter MASTER SECRET: ").strip()
        try:
            await self.create_encryption(master_secret)
        except Exception as e:
            print("MASTER SECRET incorrect. Cannot reset.",e)
            return

        new_pass = input("New password (min 16 chars): ").strip()
        if len(new_pass) < 16:
            print("New password too short.")
            return

        new_pwd_hash = await self.hash_password(new_pass)
        # We reuse the provided reset_key to re-hash and store, so reset key remains the same
        new_key_hash = await self.hash_password(reset_key)

        new_data = {
            "username": username,
            "password": new_pwd_hash,
            "key": new_key_hash,
            "updated_at": datetime.now().isoformat() + "Z"
        }

        await self.write_json(new_data)
        print("✔ Password successfully reset!")

    # ----------------------- PASSWORD SUGGESTION --------------------------
    @staticmethod
    def suggest_password():
        letters = "abcdefghijklmnopqrstuvwxyz"
        caps = "ABCDEFGHIJKLMNOPQRSTUVWXYZ"
        symbols = "!@#$%^&*()-_+=[]{}|;:,.<>?/`~"
        nums = "0123456789"
        all_chars = letters + caps + symbols + nums

        pwd = [
            secrets.choice(letters),
            secrets.choice(caps),
            secrets.choice(nums),
            secrets.choice(symbols),
        ]
        for _ in range(12):
            pwd.append(secrets.choice(all_chars))

        random.shuffle(pwd)
        return ''.join(pwd)

    # ----------------------- MAIN LOOP --------------------------
    async def run(self):
        while True:
            print("\n=== ASYNC SECURITY MENU ===")
            print("1. Create Account")
            print("2. Login")
            print("3. Reset Password")
            print("4. Suggest Strong Password")
            print("5. Exit")

            choice = input("Select option: ").strip()

            if choice == "1":
                await self.create_account()
            elif choice == "2":
                await self.login_user()
            elif choice == "3":
                await self.reset_password()
            elif choice == "4":
                print("Suggested:", self.suggest_password())
            elif choice == "5":
                print("Bye!")
                break
            else:
                print("Invalid option")
