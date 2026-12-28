import asyncio

from gate.hold import Hold


def test_it_waits_for_the_release():
    async def go():
        hold = Hold()
        await asyncio.wait_for(hold.wait(), 1)  # nothing held
        hold.hold()
        waiting = [asyncio.ensure_future(hold.wait()) for _ in range(2)]
        await asyncio.sleep(0.05)
        assert not any(w.done() for w in waiting)
        hold.release()
        await asyncio.wait_for(asyncio.gather(*waiting), 1)
    asyncio.run(go())


def test_it_ends_by_itself_unless_renewed():
    async def go():
        hold, loop = Hold(), asyncio.get_running_loop()
        hold.hold(0.2)
        loop.call_later(0.1, hold.hold, 0.3)
        started = loop.time()
        await asyncio.wait_for(hold.wait(), 2)
        assert 0.35 < loop.time() - started < 1
    asyncio.run(go())
