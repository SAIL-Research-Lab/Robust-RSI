import runpy
from pathlib import Path
from unittest.mock import Mock

import pytest

from robust_rsi.contracts.errors import RunError, ErrorCode
from robust_rsi.contracts.models import Stage, Status


def test_cluster_example():
    module = runpy.run_path(str(Path(__file__).parents[1] / "examples" / "gpu_adapter.py"))
    queue = Mock()
    cluster = module["ExampleCluster"](queue, "/state")
    stage = Stage("train", "train", gpu=1)
    cluster.preflight("pool", Mock(scenario="sample"), stage)
    queue.enqueue.return_value = "h"
    handle = cluster.submit("pool", "r", stage)
    assert handle == "h" and queue.enqueue.call_args.kwargs["gpu"] == 1
    queue.status.return_value = "done"
    queue.receipt.return_value = {"outputs": {"witness": "witness.json"}}
    assert cluster.status(handle) is Status.SUCCEEDED
    assert cluster.result(handle) == {"witness": "witness.json"}
    queue.enqueue.side_effect = TimeoutError
    with pytest.raises(RunError) as exc:
        cluster.submit("pool", "r", stage)
    assert exc.value.code is ErrorCode.SUBMIT_UNKNOWN
    queue.latest.return_value = handle
    assert cluster.lookup("pool", "r", stage.name) == handle
    cluster.cancel(handle)
    queue.cancel.assert_called_once_with(handle)
