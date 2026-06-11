import subprocess
import time
import os
import sys
import asyncio
from playwright.async_api import async_playwright

async def capture():
    # 1. Start the web server using current running python interpreter
    python_path = sys.executable

    print(f"Starting Neurodoc server via: {python_path} neurodoc.py")
    
    # Write output/stderr to files so we don't block buffer and can inspect them
    stdout_file = open("scratch/server_stdout.log", "w")
    stderr_file = open("scratch/server_stderr.log", "w")

    env = os.environ.copy()
    env["PYTHONUNBUFFERED"] = "1"
    env["PYTHONIOENCODING"] = "utf-8"

    server_process = subprocess.Popen(
        [python_path, "neurodoc.py"],
        stdout=stdout_file,
        stderr=stderr_file,
        env=env,
        text=True
    )
    
    # Wait for the server to spin up
    print("Waiting 10 seconds for server to start...")
    time.sleep(10)
    
    screenshot_path = r"c:\Users\KKAUSHIK\PycharmProjects\Neurodoc\image.jpg"
    artifact_screenshot_path = r"C:\Users\KKAUSHIK\.gemini\antigravity\brain\c39ccec1-2d03-4196-9eba-7bc153c9237f\image.jpg"
    
    try:
        async with async_playwright() as p:
            print("Launching Playwright browser...")
            browser = await p.chromium.launch(headless=True)
            context = await browser.new_context(
                viewport={"width": 1920, "height": 1080}
            )
            page = await context.new_page()
            
            print("Navigating to http://localhost:8000 ...")
            await page.goto("http://localhost:8000")
            
            # Wait for any dynamic elements to settle
            await page.wait_for_timeout(3000)
            
            print(f"Taking screenshot and saving to {screenshot_path}")
            await page.screenshot(path=screenshot_path, type="jpeg", quality=90)
            
            # Also copy to the artifacts directory so the user can easily see it/refer to it
            print(f"Saving copy to {artifact_screenshot_path}")
            await page.screenshot(path=artifact_screenshot_path, type="jpeg", quality=90)
            
            await browser.close()
            print("Screenshot captured successfully!")
    except Exception as e:
        print(f"Error occurred during screenshot capture: {e}")
        # Print logs to help debug
        stdout_file.flush()
        stderr_file.flush()
        if os.path.exists("scratch/server_stderr.log"):
            with open("scratch/server_stderr.log", "r") as err_f:
                print("--- Server Stderr ---")
                print(err_f.read())
        if os.path.exists("scratch/server_stdout.log"):
            with open("scratch/server_stdout.log", "r") as out_f:
                print("--- Server Stdout ---")
                print(out_f.read())
    finally:
        print("Terminating Neurodoc server...")
        server_process.terminate()
        try:
            server_process.wait(timeout=5)
            print("Server process exited cleanly.")
        except subprocess.TimeoutExpired:
            print("Forcing server process to kill...")
            server_process.kill()
        
        stdout_file.close()
        stderr_file.close()

if __name__ == "__main__":
    asyncio.run(capture())
