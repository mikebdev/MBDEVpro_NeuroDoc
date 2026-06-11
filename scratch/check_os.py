import asyncio
import asyncpg

async def check():
    conn = await asyncpg.connect(user='postgres', password='QWER5698', database='postgres', host='localhost', port=5432)
    rows = await conn.fetch("SELECT * FROM topic_urls WHERE LOWER(topic) LIKE '%os%' LIMIT 10")
    print("Matches:")
    for r in rows:
        print(dict(r))
    await conn.close()

asyncio.run(check())
