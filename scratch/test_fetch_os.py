import asyncio
import sys
import os

# Adjust path to import neurodoc
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from neurodoc import NeuroFlow

async def test():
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

if __name__ == "__main__":
    asyncio.run(test())
