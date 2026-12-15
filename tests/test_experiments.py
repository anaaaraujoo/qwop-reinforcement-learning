"""Training and evaluation scripts, run on the mock game with tiny models."""
import numpy as np
import pandas as pd
import pytest

pytest.importorskip("sb3_contrib")

from experiments.custom_common import ALGORITHMS, OBSERVATIONS, wrap_env  # noqa: E402
from experiments.eval_custom import (SCENARIOS, evaluate_model, read_meta,  # noqa: E402
                                     summarise, t95)
from experiments.train_custom import train_one  # noqa: E402

pytestmark = pytest.mark.filterwarnings("ignore::RuntimeWarning")

# small enough to finish in seconds
TINY = {
    "ppo": dict(n_steps=64, batch_size=32, n_epochs=1),
    "ppo_stack": dict(n_steps=64, batch_size=32, n_epochs=1),
    "recurrent_ppo": dict(n_steps=64, batch_size=32, n_epochs=1),
    "dqn": dict(learning_starts=30, buffer_size=1000, batch_size=16,
                target_update_interval=20),
    "qrdqn": dict(learning_starts=30, buffer_size=1000, batch_size=16,
                  target_update_interval=20),
}


@pytest.mark.parametrize("algo", ALGORITHMS)
def test_train_save_load_and_evaluate(algo, mock_base, tmp_path):
    factory, _ = mock_base
    path = train_one(algo, seed=1, observation="hidden_cramp", train_env="randomised",
                     timesteps=128, results_dir=tmp_path / "results",
                     models_dir=tmp_path / "models", checkpoint_freq=64,
                     base_factory=factory, overrides=TINY[algo])
    assert path.exists() and path.with_suffix(".json").exists()
    run_dir = tmp_path / "results" / "randomised-hidden_cramp" / algo / "seed_1"
    assert (run_dir / "train.monitor.csv").exists()
    assert (run_dir / "episodes.csv").exists()
    assert list((run_dir / "checkpoints").glob("*_steps.zip"))

    meta = read_meta(path, {})
    assert meta["algo"] == algo and meta["train_steps"] == 128
    model = ALGORITHMS[algo]["cls"].load(path, device="cpu")

    venv = wrap_env(factory(), meta["observation"], meta["n_stack"],
                    **SCENARIOS["cramp_both"])
    rows = evaluate_model(model, venv, n_episodes=3, seed=0)
    assert len(rows) == 3 and rows[0]["steps"] == 20


def test_refuses_to_overwrite_a_model(mock_base, tmp_path):
    factory, _ = mock_base
    kwargs = dict(algo="ppo", seed=1, observation="hidden_cramp", train_env="randomised",
                  timesteps=64, results_dir=tmp_path, models_dir=tmp_path,
                  base_factory=factory, overrides=TINY["ppo"])
    train_one(**kwargs)
    with pytest.raises(FileExistsError):
        train_one(**kwargs)
    train_one(**kwargs, overwrite=True)


@pytest.mark.parametrize("observation,size", [("hidden_cramp", 63), ("hidden_all", 60),
                                              ("visible_cramp", 65)])
def test_observation_settings(observation, size, mock_base):
    factory, _ = mock_base
    assert wrap_env(factory(), observation).observation_space.shape == (size,)
    assert wrap_env(factory(), observation, n_stack=4).observation_space.shape == (4 * size,)
    assert set(OBSERVATIONS) >= {observation}


def test_model_with_wrong_observation_is_rejected(mock_base, tmp_path):
    factory, _ = mock_base
    path = train_one("ppo", 1, "hidden_cramp", "randomised", 64, tmp_path, tmp_path,
                     base_factory=factory, overrides=TINY["ppo"])
    model = ALGORITHMS["ppo"]["cls"].load(path, device="cpu")
    with pytest.raises(ValueError, match="hidden_all|observation"):
        evaluate_model(model, wrap_env(factory(), "hidden_all"), 1, 0)


def test_cramp_is_hidden_in_every_trained_setting():
    # visible_cramp is only a reference run; the others must not leak the flag
    for name in ("hidden_cramp", "hidden_all"):
        assert OBSERVATIONS[name]["observe_cramp"] is False


def test_evaluation_is_repeatable(mock_base, tmp_path):
    factory, _ = mock_base
    path = train_one("ppo", 1, "hidden_cramp", "randomised", 64, tmp_path, tmp_path,
                     base_factory=factory, overrides=TINY["ppo"])
    model = ALGORITHMS["ppo"]["cls"].load(path, device="cpu")
    runs = []
    for _ in range(2):
        venv = wrap_env(factory(), "hidden_cramp", **SCENARIOS["train_distribution"])
        runs.append(pd.DataFrame(evaluate_model(model, venv, 6, seed=7)))
    pd.testing.assert_frame_equal(runs[0], runs[1])


def test_summary_averages_over_seeds_then_episodes():
    rows = []
    for seed, distances in {1: [10, 20], 2: [30, 30], 3: [50, 50]}.items():
        for d in distances:
            rows.append(dict(group="g", train_steps=-1, scenario="s", seed=seed,
                             max_distance=d, total_reward=0, steps=1, success=0,
                             fell=1, cramp_happened=0))
    summary = summarise(pd.DataFrame(rows)).iloc[0]
    assert summary["n_seeds"] == 3
    assert summary["max_distance"] == pytest.approx((15 + 30 + 50) / 3)
    assert summary["max_distance_ci95"] > 0


def test_confidence_interval_factor():
    assert t95(2) == pytest.approx(4.303)
    assert t95(11) == pytest.approx(2.228)  # table value at df 10, i.e. not too narrow
    assert t95(0) != t95(0)  # NaN: one seed gives no interval


def test_agent_gets_no_signal_when_the_cramp_happens(mock_base):
    factory, sent = mock_base
    venv = wrap_env(factory(), "hidden_cramp", eval_mode=True, p_cramp=1,
                    cramp_steps=(3, 3), cramp_side=-1)
    venv.seed(0)
    context = [venv.reset()[0][60:]]
    for _ in range(6):
        obs, *_ = venv.step([0])
        context.append(obs[0][60:])
    assert {"cramp": {"leftKnee": 0.5}} in sent  # the cramp did happen
    assert venv.observation_space.shape == (63,)
    assert all((c == context[0]).all() for c in context)  # and nothing changed


def test_evaluation_script_end_to_end(mock_base, tmp_path, monkeypatch):
    import sys

    from experiments import eval_custom

    factory, _ = mock_base
    for algo in ("ppo", "qrdqn"):
        for seed in (1, 2):
            train_one(algo, seed, "hidden_cramp", "randomised", 64, tmp_path / "r",
                      tmp_path / "m", base_factory=factory, overrides=TINY[algo])
    monkeypatch.setattr(eval_custom, "make_base_env", factory)
    monkeypatch.setattr(sys, "argv", [
        "eval_custom", "--models", str(tmp_path / "m" / "*" / "*.zip"),
        "--scenarios", "nominal", "cramp_both", "--episodes", "2",
        "--out", str(tmp_path / "eval")])
    eval_custom.main()

    episodes = pd.read_csv(tmp_path / "eval" / "episodes.csv")
    assert len(episodes) == 4 * 2 * 2  # 4 models x 2 scenarios x 2 episodes
    summary = pd.read_csv(tmp_path / "eval" / "summary.csv")
    assert set(summary["group"]) == {"randomised-hidden_cramp/ppo",
                                     "randomised-hidden_cramp/qrdqn"}
    assert (summary["n_seeds"] == 2).all()
    assert (tmp_path / "eval" / "plots" / "max_distance_by_scenario.png").exists()


@pytest.mark.parametrize("name,algo,seed", [
    ("ppo_seed_10.zip", "ppo", 10),
    ("dqn_seed_2010.zip", "dqn", 2010),
    ("recurrent_ppo_seed_3.zip", "recurrent_ppo", 3),
    ("ppo_stack_50000_steps.zip", "ppo_stack", -1),
])
def test_part1_models_are_recognised_without_a_settings_file(name, algo, seed, tmp_path):
    meta = read_meta(tmp_path / name, {})
    assert (meta["algo"], meta["seed"]) == (algo, seed)
    assert (meta["observation"], meta["train_env"]) == ("hidden_all", "original")
    assert meta["group"] == f"original-hidden_all/{algo}"
    assert read_meta(tmp_path / name, {"observation": "hidden_cramp"})["observation"] == "hidden_cramp"


def test_baselines_go_through_the_evaluation_script(mock_base, tmp_path, monkeypatch):
    import sys

    from experiments import eval_custom

    factory, _ = mock_base
    monkeypatch.setattr(eval_custom, "make_base_env", factory)
    monkeypatch.setattr(sys, "argv", [
        "eval_custom", "--baselines", "random", "idle", "--baseline-seeds", "1", "2",
        "--scenarios", "nominal", "--episodes", "3", "--out", str(tmp_path / "eval")])
    eval_custom.main()  # no trained models needed

    episodes = pd.read_csv(tmp_path / "eval" / "episodes.csv")
    assert set(episodes["group"]) == {"baseline/random", "baseline/idle"}
    assert (episodes[episodes["group"] == "baseline/random"]["seed"].nunique()) == 2
    assert (episodes[episodes["group"] == "baseline/idle"]["seed"].nunique()) == 1
    summary = pd.read_csv(tmp_path / "eval" / "summary.csv")
    assert summary.set_index("group")["n_seeds"].to_dict() == {"baseline/idle": 1,
                                                                "baseline/random": 2}


def test_baseline_policies():
    from experiments.eval_custom import Baseline

    obs = np.zeros((1, 63))
    idle = Baseline("idle", 9, seed=0)
    assert all(idle.predict(obs)[0][0] == 0 for _ in range(20))  # never presses a key
    a, b = Baseline("random", 9, seed=7), Baseline("random", 9, seed=7)
    runs = [[p.predict(obs)[0][0] for _ in range(50)] for p in (a, b)]
    assert runs[0] == runs[1]  # same seed, same actions
    assert set(runs[0]) <= set(range(9)) and len(set(runs[0])) > 3
    other = [Baseline("random", 9, seed=8).predict(obs)[0][0] for _ in range(50)]
    assert other != runs[0]


def test_plot_distance_reads_training_logs(mock_base, tmp_path, monkeypatch, capsys):
    import sys

    from experiments import plot_distance

    factory, _ = mock_base
    for seed in (1, 2):
        train_one("ppo", seed, "hidden_cramp", "randomised", 400, tmp_path / "r",
                  tmp_path / "m", base_factory=factory, overrides=TINY["ppo"])
    monkeypatch.setattr(sys, "argv", ["plot_distance", "--results-dir", str(tmp_path / "r"),
                                      "--window", "5"])
    plot_distance.main()
    assert (tmp_path / "r" / "plots" / "distance_randomised-hidden_cramp.png").exists()
    assert "seeds 2" in capsys.readouterr().out


def test_mean_over_seeds_uses_the_shortest_run():
    from experiments.plot_distance import mean_over_seeds

    a = (np.array([0, 100, 200]), np.array([0.0, 1.0, 2.0]))
    b = (np.array([0, 100]), np.array([2.0, 3.0]))
    axis, mean = mean_over_seeds([a, b])
    assert axis[-1] == 100 and mean[0] == 1.0 and mean[-1] == 2.0


def test_watch_script_replays_a_model(mock_base, tmp_path, capsys):
    from experiments.watch_custom import watch

    factory, _ = mock_base
    path = train_one("recurrent_ppo", 1, "hidden_cramp", "randomised", 64, tmp_path / "r",
                     tmp_path / "m", base_factory=factory, overrides=TINY.get("recurrent_ppo", {}))
    watch(path, "cramp_both", episodes=2, pause=0, make_env=factory)
    assert capsys.readouterr().out.count("Episode ") == 2


def test_set_option_parsing():
    from experiments.custom_common import LinearSchedule
    from experiments.train_custom import parse_overrides

    got = parse_overrides("ppo", ["learning_rate=1e-4", "ent_coef=0.02", "n_epochs=5",
                                  "policy_kwargs.net_arch=[64,64]"])
    assert got["learning_rate"] == 1e-4 and got["n_epochs"] == 5
    assert got["policy_kwargs"]["net_arch"] == [64, 64]
    assert ALGORITHMS["ppo"]["kwargs"]["policy_kwargs"]["net_arch"] == [256, 256]  # not changed

    schedule = parse_overrides("ppo", ["learning_rate=linear:3e-4"])["learning_rate"]
    assert isinstance(schedule, LinearSchedule)
    assert (schedule(1.0), schedule(0.5), schedule(0.0)) == (3e-4, 1.5e-4, 0.0)

    assert parse_overrides("ppo", []) == {}
    with pytest.raises(SystemExit):  # a typo must not be ignored
        parse_overrides("ppo", ["learnin_rate=1e-4"])
    with pytest.raises(SystemExit):
        parse_overrides("ppo", ["learning_rate"])
    with pytest.raises(SystemExit):
        parse_overrides("ppo", ["lstm_hidden_size=64"])  # not a PPO setting


def test_tagged_run_keeps_its_own_folders_and_settings(mock_base, tmp_path):
    from experiments.custom_common import LinearSchedule

    factory, _ = mock_base
    default = train_one("ppo", 1, "hidden_cramp", "randomised", 128, tmp_path / "r",
                        tmp_path / "m", base_factory=factory, overrides=TINY["ppo"])
    tuned = train_one("ppo", 1, "hidden_cramp", "randomised", 128, tmp_path / "r",
                      tmp_path / "m", base_factory=factory, tag="lrlinear",
                      overrides=dict(TINY["ppo"], learning_rate=LinearSchedule(1e-3)))
    assert default != tuned and default.exists() and tuned.exists()
    assert tuned.parent.name == "randomised-hidden_cramp-lrlinear"
    assert (tmp_path / "r" / "randomised-hidden_cramp-lrlinear" / "ppo" / "seed_1").is_dir()

    meta = read_meta(tuned, {})
    assert meta["tag"] == "lrlinear" and meta["overrides"]["learning_rate"] == "linear:0.001"
    assert meta["group"] == "randomised-hidden_cramp-lrlinear/ppo"  # kept apart in tables
    assert read_meta(default, {})["group"] == "randomised-hidden_cramp/ppo"

    model = ALGORITHMS["ppo"]["cls"].load(tuned, device="cpu")  # the schedule survives saving
    assert model.lr_schedule(0.5) == 5e-4


@pytest.mark.parametrize("algo", ["ppo", "recurrent_ppo", "qrdqn"])
def test_stochastic_evaluation_is_repeatable(algo, mock_base, tmp_path):
    factory, _ = mock_base
    path = train_one(algo, 1, "hidden_cramp", "randomised", 128, tmp_path / "r",
                     tmp_path / "m", base_factory=factory, overrides=TINY[algo])
    meta = read_meta(path, {})
    model = ALGORITHMS[algo]["cls"].load(path, device="cpu")
    runs = []
    for _ in range(2):
        venv = wrap_env(factory(), meta["observation"], meta["n_stack"], **SCENARIOS["nominal"])
        runs.append(evaluate_model(model, venv, 3, seed=5, deterministic=False))
    assert [r["steps"] for r in runs[0]] == [20] * 3
    assert runs[0] == runs[1]


def test_stochastic_flag_marks_the_groups(mock_base, tmp_path, monkeypatch):
    import sys

    from experiments import eval_custom

    factory, _ = mock_base
    train_one("ppo", 1, "hidden_cramp", "randomised", 64, tmp_path / "r", tmp_path / "m",
              base_factory=factory, overrides=TINY["ppo"])
    monkeypatch.setattr(eval_custom, "make_base_env", factory)
    monkeypatch.setattr(sys, "argv", [
        "eval_custom", "--models", str(tmp_path / "m" / "*" / "*.zip"), "--stochastic",
        "--scenarios", "nominal", "--episodes", "2", "--out", str(tmp_path / "eval")])
    eval_custom.main()
    summary = pd.read_csv(tmp_path / "eval" / "summary.csv")
    assert list(summary["group"]) == ["randomised-hidden_cramp/ppo~sampled"]


def test_no_cramp_training_environment_never_cramps_but_randomises(mock_base, tmp_path):
    factory, sent = mock_base
    path = train_one("ppo", 1, "hidden_cramp", "no_cramp", 200, tmp_path / "r", tmp_path / "m",
                     base_factory=factory, overrides=TINY["ppo"])
    assert path.parent.name == "no_cramp-hidden_cramp"
    episodes = pd.read_csv(tmp_path / "r" / "no_cramp-hidden_cramp" / "ppo" / "seed_1" / "episodes.csv")
    assert len(episodes) > 3
    assert not episodes["cramp_happened"].any()  # never a cramp...
    assert episodes["mass"].nunique() > 1 and episodes["gravity"].nunique() > 1  # ...bodies vary
