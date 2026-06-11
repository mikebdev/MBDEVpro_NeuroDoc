import asyncio
import asyncpg

async def check():
    conn = await asyncpg.connect(user='postgres', password='QWER5698', database='postgres', host='localhost', port=5432)
    print("Tables:")
    rows = await conn.fetch("SELECT table_name FROM information_schema.tables WHERE table_schema='public'")
    for r in rows:
        print("-", r['table_name'])
    await conn.close()

asyncio.run(check())
