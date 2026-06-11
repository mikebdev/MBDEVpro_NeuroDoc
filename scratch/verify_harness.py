import asyncio
import sys
import os

# Adjust path to import neurodoc
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from neurodoc import NeuroFlow

async def test_os_fetch():
    print("=================== STARTING NEURODOC SYSTEM HARNESS ===================")
    print("Initializing NeuroFlow...")
    await NeuroFlow.initialize()
    
    nfx = NeuroFlow(num_workers=1)
    print("Unlocking/Logging in programmatically...")
    nfx.flow.command_handler.locked = False
    
    cmd = "Neurodoc fetch os --file"
    print(f"Executing: '{cmd}'")
    result = await nfx.flow.handle_input(cmd)
    print("Execution result type:", type(result))
    print("Execution result:", result)
    
    output_path = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "output.json")
    if os.path.exists(output_path):
        size = os.path.getsize(output_path)
        print(f"Success! Output written to {output_path} ({size} bytes).")
    else:
        print("Error: output.json was not written.")
    print("=========================================================================")

if __name__ == "__main__":
    asyncio.run(test_os_fetch())
