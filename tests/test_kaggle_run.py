from kaggle_run import take


def test_two_workers_share_one_list(tmp_path):
    jobs = list("abcde")
    first, second = take(jobs, tmp_path), take(jobs, tmp_path)
    assert [next(first), next(second), next(second), next(first), *second, *first] == jobs


def test_one_worker_does_everything(tmp_path):
    assert list(take(["x", "y"], tmp_path)) == ["x", "y"]
