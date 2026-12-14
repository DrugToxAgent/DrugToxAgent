from utils import publish, query, snapshot
from utils.logger import safe_call

def test():
    safe_call(
        publish,
        run_id="114514",
        topic="toxicity",
        payload={"1": 111, "2": 222},
        agent="ABCD",
    )
    safe_call(
        publish,
        run_id="1919",
        topic="toxicity",
        payload={"1": 111, "2": 222},
        agent="ABCD",
    )
#正常运行
    safe_call(
        publish,
        run_id="114514",
        topic="to",
        payload={"1": 111, "2": 222},
        agent="ABCD",
    )
#报错（topic）
    safe_call(
        query,
        topic="toxicity",
    )
#正常(无runid)
    safe_call(
        query,
        topic="toxicity",
        run_id="114514"
    )
#正常（有runid）
    safe_call(
        query,
        topic="toxicity",
        run_id="0"
    )
#报错（runid错误）
    print(safe_call(
        snapshot,
        run_id="114514"
    ))
#正常
    print(safe_call(
        snapshot,
        run_id="0"
    ))
#KONG（runid错）