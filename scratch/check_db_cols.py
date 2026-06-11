import asyncio
import asyncpg

async def check():
    conn = await asyncpg.connect(user='postgres', password='QWER5698', database='postgres', host='localhost', port=5432)
    print("topic_urls columns:")
    rows = await conn.fetch("SELECT column_name, data_type FROM information_schema.columns WHERE table_name = 'topic_urls'")
    for r in rows:
        print(f"  {r['column_name']}: {r['data_type']}")
        
    print("\ntopic_urls sample:")
    rows = await conn.fetch("SELECT * FROM topic_urls LIMIT 5")
    for r in rows:
        print(dict(r))
    await conn.close()

asyncio.run(check())
