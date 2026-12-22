from unittest import IsolatedAsyncioTestCase
from unittest.mock import AsyncMock, MagicMock, patch

import aiohttp

from foxhole_rag.aedile import AEDILE_URL, aedile_answer
from foxhole_rag_pipe import Pipe
from foxhole_rag_pipe_v2 import Pipe as PipeV2


class AedileTest(IsolatedAsyncioTestCase):
    async def test_calculates_in_both_pipes_and_streams_the_same_answer(self):
        examples = (
            ("How many 75mm to kill Silverhand?", False),
            ("Сколько снарядов 75 мм нужно, чтобы уничтожить Silverhand?", True),
        )
        for module, pipe_class in (("foxhole_rag_pipe", Pipe), ("foxhole_rag_pipe_v2", PipeV2)):
            for question, stream in examples:
                with self.subTest(pipe=module, question=question), patch(f"{module}.aiohttp.ClientSession") as client:
                    session = client.return_value.__aenter__.return_value
                    session.post = MagicMock()
                    response = session.post.return_value.__aenter__.return_value
                    response.raise_for_status = MagicMock()
                    response.json = AsyncMock(return_value={
                        "answer": "It takes 3 75mm to kill a Silverhand",
                        "game_version": "U68",
                    })
                    answer = await pipe_class().pipe({
                        "messages": [{"role": "user", "content": question}], "stream": stream,
                    })
                    if stream:
                        answer = "".join([chunk async for chunk in answer])
                    self.assertIn("It takes 3 75mm", answer)
                    self.assertIn("[Aedile]", answer)
                    self.assertIn("U68", answer)
                    session.post.assert_called_once()
                    self.assertEqual(session.post.call_args.args[0], f"{AEDILE_URL}/calculate")
                    self.assertEqual(session.post.call_args.kwargs["json"], {
                        "operation": "kill", "weapon": "75mm", "target": "Silverhand",
                    })

    async def test_regular_questions_skip_aedile(self):
        session = MagicMock()
        self.assertIsNone(await aedile_answer(session, AEDILE_URL, "How many crew does Silverhand need?"))
        session.post.assert_not_called()

    async def test_calculator_outage_returns_a_direct_message(self):
        session = MagicMock()
        session.post.return_value.__aenter__.side_effect = aiohttp.ClientConnectionError
        answer = await aedile_answer(session, AEDILE_URL, "How many 68mm to disable HTD?")
        self.assertIn("currently unavailable", answer)
        self.assertEqual(session.post.call_args.kwargs["json"]["operation"], "disable")
