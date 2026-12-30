from pathlib import Path

from terraexplorer.cli import main


def test_passes_command_reports_full_catalogue(capsys) -> None:
    assert main(["passes"]) == 0

    output = capsys.readouterr().out
    assert "001  Reset" in output
    assert "107  Final Cleanup" in output


def test_generate_command_writes_requested_outputs(tmp_path: Path) -> None:
    png = tmp_path / "world.png"
    npz = tmp_path / "world.npz"
    metadata = tmp_path / "world.json"

    result = main(
        [
            "generate",
            "--seed",
            "cli-test",
            "--png",
            str(png),
            "--npz",
            str(npz),
            "--json",
            str(metadata),
            "--quiet",
        ]
    )

    assert result == 0
    assert png.is_file()
    assert npz.is_file()
    assert metadata.is_file()


def test_generate_gif_respects_config_and_difficulty_is_metadata_only(tmp_path: Path) -> None:
    from PIL import Image

    from terraexplorer.config import Difficulty, WorldConfig
    from terraexplorer.pipeline import generate_world

    gif = tmp_path / "preview.gif"
    result = main(["generate", "--seed", "cli-gif", "--gif", str(gif), "--quiet"])
    assert result == 0
    assert gif.is_file()
    with Image.open(gif) as anim:
        assert anim.n_frames == 25

    classic = generate_world(WorldConfig(seed="diff-check", difficulty=Difficulty.CLASSIC))
    master = generate_world(WorldConfig(seed="diff-check", difficulty=Difficulty.MASTER))
    assert classic.metadata["difficulty"] == "classic"
    assert master.metadata["difficulty"] == "master"
    assert (classic.tiles == master.tiles).all()
