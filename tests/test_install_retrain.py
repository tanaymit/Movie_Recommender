"""deploy/install_retrain.sh: the scheduled-update crontab entry (fake crontab, never the real one)."""

import os
import subprocess

import pytest

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
INSTALLER = os.path.join(REPO, "deploy", "install_retrain.sh")


@pytest.fixture
def cron(tmp_path):
    store = tmp_path / "crontab.txt"
    script = tmp_path / "crontab"
    script.write_text(f"""#!/usr/bin/env bash
store={store}
case "$1" in
    -l) [ -f "$store" ] && cat "$store" || exit 1 ;;
    -r) rm -f "$store" ;;
    -) cat > "$store" ;;
esac
""")
    script.chmod(0o755)
    return script, store, tmp_path


def install(cron, *args):
    script, _, tmp = cron
    return subprocess.run(["bash", INSTALLER, "--data-dir", str(tmp / "data"), *args],
                          env={**os.environ, "CRONTAB": str(script)}, capture_output=True, text=True)


def test_default_is_daily_at_the_converted_time_and_tagged(cron):
    r = install(cron)
    assert r.returncode == 0, r.stderr
    (line,) = cron[1].read_text().splitlines()
    assert line.endswith("# team24-retrain:team24-rec-8082")
    assert "scripts/retrain_and_deploy.sh --port 8082" in line and "retrain_cron.log" in line
    assert "TEAM24_DATA_DIR=" in line and "date -u" not in line     # daily: no day condition
    local = subprocess.run(["date", "-d", "11:30 UTC", "+%-M %-H"], capture_output=True, text=True).stdout.split()
    assert line.startswith(f"{local[0]} {local[1]} * * * ")


def test_every_days_uses_epoch_day_residue_with_escaped_percent(cron):
    install(cron, "--every-days", "2", "--offset", "1")
    line = cron[1].read_text()
    assert "\\%s" in line and "% 2 )) -eq 1" in line


def test_idempotent_keeps_other_entries_and_uninstalls(cron):
    cron[1].write_text("* * * * * echo keep # something-else\n")
    assert install(cron).returncode == 0 and install(cron, "--time", "12:00").returncode == 0
    lines = cron[1].read_text().splitlines()
    assert len(lines) == 2 and lines[0].endswith("something-else")
    assert sum("team24-retrain" in l for l in lines) == 1
    assert install(cron, "--uninstall").returncode == 0
    assert cron[1].read_text().splitlines() == ["* * * * * echo keep # something-else"]
    assert install(cron, "--uninstall").returncode == 0


def test_dry_run_changes_nothing_and_lists_next_runs(cron):
    r = install(cron, "--dry-run", "--every-days", "2")
    assert r.returncode == 0 and "next runs:" in r.stdout and "team24-retrain" in r.stdout
    assert not cron[1].exists()


@pytest.mark.parametrize("args", [["--time", "25:00"], ["--every-days", "0"], ["--every-days", "2", "--offset", "2"],
                                  ["--container", "bad name;rm"], ["--extra", "a%b"], ["--bogus"]])
def test_bad_arguments_are_rejected(cron, args):
    assert install(cron, *args).returncode == 2
    assert not cron[1].exists()


def test_extra_args_are_passed_through(cron):
    install(cron, "--extra", "--num-messages 10000000 --max-data-age-hours 12")
    assert "--port 8082 --num-messages 10000000 --max-data-age-hours 12 >>" in cron[1].read_text()


def test_allow_during_experiment_is_baked_into_the_cron_command(cron):
    install(cron, "--allow-during-experiment")
    assert "--port 8082 --allow-during-experiment >>" in cron[1].read_text()
    install(cron)    # re-install without it: default is refusing again
    assert "--allow-during-experiment" not in cron[1].read_text()


def test_cron_line_carries_xdg_runtime_dir_for_the_deploy_lock(tmp_path):
    """The watchdog looks for the deploy lock in XDG_RUNTIME_DIR; the retrain's deploy must use the same dir."""
    import os
    import subprocess
    repo = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    env = dict(os.environ, XDG_RUNTIME_DIR="/run/user/4242", CRONTAB="true")
    out = subprocess.run(["bash", os.path.join(repo, "deploy/install_retrain.sh"), "--data-dir", str(tmp_path),
                          "--dry-run"], env=env, capture_output=True, text=True, check=True).stdout
    line = next(l for l in out.splitlines() if "team24-retrain:" in l)
    assert "XDG_RUNTIME_DIR=/run/user/4242 " in line
