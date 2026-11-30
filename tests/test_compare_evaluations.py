import csv
import json
import pytest
from scripts.compare_evaluations import compare, FIELDS


def run(tmp_path, name, reward='1', time='1', checkpoint='abc'):
    folder = tmp_path / name
    folder.mkdir()
    (folder / 'manifest.json').write_text(json.dumps(dict(
        status='complete', episode_seeds=[1000], checkpoint_sha256=checkpoint)))
    row = {field: '0' for field in FIELDS}
    row.update(eval_episode_seed=1000, episode_return=reward, wall_seconds=time)
    with (folder / 'episodes.csv').open('w', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=row.keys())
        writer.writeheader()
        writer.writerow(row)
    return folder


def test_timing_ignored_but_return_difference_detected(tmp_path):
    a = run(tmp_path, 'a')
    b = run(tmp_path, 'b', time='99')
    assert compare(a, b)['matching_outcomes']
    c = run(tmp_path, 'c', reward='-1')
    assert compare(a, c)['first_differing_episode'] == 1000


def test_identical_outcomes_do_not_hide_wrong_checkpoint(tmp_path):
    result = compare(run(tmp_path, 'a'), run(tmp_path, 'b', checkpoint='different'))
    assert result['matching_outcomes']
    assert not result['matching_protocol']


def test_duplicate_episode_rejected(tmp_path):
    a = run(tmp_path, 'a')
    f = a / 'episodes.csv'
    with f.open('a') as handle:
        handle.write(f.read_text().splitlines()[-1] + '\n')
    with pytest.raises(ValueError, match='duplicate seed'):
        compare(a, a)
