from __future__ import annotations

"""Small Tkinter-based file/directory pickers with per-repo persistence.

This module provides thin wrappers around :mod:`tkinter.filedialog` and a few
lightweight helpers for persisting arbitrary per-repo state (e.g., remembered
paths or connection details). It:

- Remembers the last-used directory for each logical dialog (via a user-provided
    ``key``), stored in an INI file.
- Stores that INI file *per git repository* by locating the nearest ``.git``
    directory and writing to ``<repo>/.config/file_dialog.ini``.

The intent is to make CLI or script workflows less annoying: the next time you
open a dialog or need to remember a setting, the helper starts in the state you
left it in.
"""

from pathlib import Path
import configparser
from typing import Literal, overload
from tkinter import Tk, filedialog

CONFIG_DIRNAME = ".config"


def find_repo_root(start: Path | None = None, prefer_cwd: bool = True) -> Path:
    """Find the git repository root to use for per-repo configuration.

    This walks upward from ``start`` (default: current working directory) until a
    directory containing a ``.git`` folder is found.

    Parameters
    ----------
    start:
        Path to start searching from. If omitted, uses the current working
        directory.
    prefer_cwd:
        When True (default), the repository that contains the current working
        directory is preferred over the repository containing ``start``.

        This matters when calling these helpers from code that lives inside an
        installed package: ``start`` might point into ``site-packages`` while the
        *user* is running a script inside their own git repo. Preferring CWD keeps
        the remembered dialog locations stored alongside the user's project.

    Returns
    -------
    Path
        The repository root if one can be found, otherwise a best-effort
        fallback (drive root / filesystem anchor / ``start``).
    """

    def _git_root(path: Path) -> Path | None:
        for candidate in [path] + list(path.parents):
            if (candidate / ".git").exists():
                return candidate
        return None

    path = Path(start or Path.cwd()).resolve()
    start_root = _git_root(path)
    cwd_root = _git_root(Path.cwd().resolve()) if prefer_cwd else None

    if prefer_cwd and cwd_root is not None:
        if start_root is None or start_root != cwd_root:
            return cwd_root

    # Fall back to filesystem root/anchor when we're not inside a git repository.
    return start_root or cwd_root or (path.anchor and Path(path.anchor)) or path


def get_config_path(
    filename: str = "file_dialog.ini",
    start: Path | None = None,
    prefer_cwd: bool = True,
) -> Path:
    """Return a file path inside the repo's ``.config`` directory.

    This is a small convenience for other modules that want to store per-repo
    state in the same place as these dialogs.
    """
    repo_root = find_repo_root(start, prefer_cwd=prefer_cwd)
    config_dir = repo_root / CONFIG_DIRNAME
    config_dir.mkdir(parents=True, exist_ok=True)
    return config_dir / filename


def _load_config(
    config_path: Path,
    section: str = "paths",
) -> configparser.ConfigParser:
    """Load the INI config file and ensure ``section`` exists."""
    config = configparser.ConfigParser()
    if config_path.exists():
        config.read(config_path)
    if section not in config:
        config[section] = {}
    return config


def _save_config(config_path: Path, config: configparser.ConfigParser) -> None:
    """Persist the INI config to disk (UTF-8 encoded)."""
    with config_path.open("w", encoding="utf-8") as fh:
        config.write(fh)


def _get_last_dir(
    config: configparser.ConfigParser,
    key: str,
    default_dir: Path,
    section: str = "paths",
) -> Path:
    """Return the last remembered directory for ``key``.

    If the key has not been stored yet, returns ``default_dir``.
    """
    stored = config[section].get(key)
    return Path(stored).expanduser() if stored else default_dir


def _remember_last_dir(
    config_path: Path,
    config: configparser.ConfigParser,
    key: str,
    directory: Path,
    section: str = "paths",
) -> None:
    """Store the directory for ``key`` in the INI file."""
    config[section][key] = str(directory)
    _save_config(config_path, config)


# ask_open_file is an alias for prompt_file_dialog, for backwards compatibility
def ask_open_file(
    key: str,
    title: str,
    filetypes: tuple[tuple[str, str], ...] | list[tuple[str, str]] = (
        ("All files", "*.*"),),
    default_dir: Path | None = None,
    start: Path | None = None,
) -> Path | None:
    """Ask the user to select a file.

    This is an alias for :func:`prompt_file_dialog`, which is the preferred
    name for new code.
    """
    return pick_file(
        key=key,
        title=title,
        filetypes=filetypes,
        default_dir=default_dir,
        start=start,
    )


def pick_file(
    key: str,
    title: str,
    filetypes: tuple[tuple[str, str], ...] | list[tuple[str, str]] = (
        ("All files", "*.*"),),
    default_dir: Path | None = None,
    start: Path | None = None,
) -> Path | None:
    """Ask the user to select a file.

    The dialog starts in the last directory used for the same ``key`` and stores
    the directory again after a successful selection.

    Parameters
    ----------
    key:
        Stable identifier used to remember the last-used directory in the INI
        file (e.g. ``"calibration_csv"``).
    title:
        Dialog title.
    filetypes:
        File type filters in the format expected by Tkinter. Note: the current
        implementation always passes an "All files" filter to Tkinter.
    default_dir:
        Fallback directory if no directory has been remembered for ``key``.
        Defaults to the repository root.
    start:
        Optional path used as a hint for locating the repository root.

    Returns
    -------
    Path | None
        The selected file path, or None when the user cancels.
    """
    filename = "file_dialog.ini"
    section = "paths"
    repo_root = find_repo_root(start, prefer_cwd=True)
    config_path = get_config_path(filename, start=start, prefer_cwd=True)
    config = _load_config(config_path, section=section)

    fallback_dir = default_dir or repo_root
    initial_dir = _get_last_dir(config, key, fallback_dir, section=section)

    # Tkinter requires a root window even when we only show a file dialog.
    # We hide it so we don't get an extra empty window popping up.
    root = Tk()
    root.overrideredirect(True)  # Remove window decorations
    root.geometry("0x0+0+0")  # Make it tiny and offscreen
    root.withdraw()

    # Center the root window (helps with macOS dialog positioning).
    # Some Tk builds don't include tk::PlaceWindow, hence the broad except.
    try:
        root.eval('tk::PlaceWindow . center')
    except Exception:
        pass  # Fallback if tk::PlaceWindow not available

    # Keep a small UX hint in the console for CLI workflows.
    print(title, end=" ")
    print("(use Alt+Tab if window was accidentally unfocussed)")
    path = filedialog.askopenfilename(title=title, initialdir=str(initial_dir),
                                      filetypes=filetypes)
    root.destroy()
    if not path:
        return None

    chosen_path = Path(path).expanduser().resolve()
    _remember_last_dir(
        config_path, config, key, chosen_path.parent, section=section
    )
    return chosen_path


@overload
def ask_directory(
    key: str | None,
    title: str = "Select directory",
    default_dir: Path | None = None,
    start: Path | None = None,
    multiple: Literal[False] = False,
) -> Path:
    ...


@overload
def ask_directory(
    key: str | None,
    title: str = "Select directory",
    default_dir: Path | None = None,
    start: Path | None = None,
    multiple: Literal[True] = True,
) -> list[Path]:
    ...


def ask_directory(
    key: str | None,
    title: str = "Select directory",
    default_dir: Path | None = None,
    start: Path | None = None,
    multiple: bool = False,
) -> Path | list[Path]:
    """Ask the user to select a directory.

    This is an alias for :func:`open_folder_picker`, which is the preferred
    name for new code.
    """
    return pick_folder(
        key=key,
        title=title,
        default_dir=default_dir,
        start=start,
        multiple=multiple,
    )


@overload
def pick_folder(
    key: str | None,
    title: str = "Select directory",
    default_dir: Path | None = None,
    start: Path | None = None,
    multiple: Literal[False] = False,
) -> Path:
    ...


@overload
def pick_folder(
    key: str | None,
    title: str = "Select directory",
    default_dir: Path | None = None,
    start: Path | None = None,
    multiple: Literal[True] = True,
) -> list[Path]:
    ...


def pick_folder(
    key: str | None,
    title: str = "Select directory",
    default_dir: Path | None = None,
    start: Path | None = None,
    multiple: bool = False,
) -> Path | list[Path]:
    """Ask the user to select a directory.

    Works like :func:`open_file_picker`, but uses a directory picker and remembers
    the last used directory per ``key``. Pass ``None`` to disable remembering
    and always start in ``default_dir`` (or the repository root).

    Parameters
    ----------
    multiple:
        When True, repeatedly prompts for directories until the user cancels,
        and returns all selected directories. Defaults to False.
    default_dir:
        Directory to open in the picker when no directory has been remembered
        for ``key``. Defaults to the repository root. When ``key`` is None,
        this is always the starting directory.
    key:
        Stable identifier for remembering the last-used directory, or None to
        disable reading and writing a remembered directory.
    start:
        Optional path used as a hint for locating the repository config. It
        does not set the picker's initial directory; use ``default_dir`` for
        that.

    Returns
    -------
    Path | list[Path] | None
        A selected directory path (default mode), a list of selected
        directory paths (``multiple=True``), or None when cancelled.
    """
    repo_root = find_repo_root(start, prefer_cwd=True)
    fallback_dir = default_dir or repo_root
    section = "paths"
    config_state: tuple[Path, configparser.ConfigParser] | None = None
    if key is not None:
        filename = "file_dialog.ini"
        config_path = get_config_path(filename, start=start, prefer_cwd=True)
        config = _load_config(config_path, section=section)
        config_state = config_path, config
        initial_dir = _get_last_dir(
            config, key, fallback_dir, section=section
        )
    else:
        initial_dir = fallback_dir

    # Create and hide a root window; required for the dialog to work.
    root = Tk()
    root.overrideredirect(True)
    root.geometry("0x0+0+0")
    root.withdraw()

    try:
        root.eval('tk::PlaceWindow . center')
    except Exception:
        pass

    print(title, end=" ")
    print("(use Alt+Tab if window was accidentally unfocussed)")

    if not multiple:
        selected = filedialog.askdirectory(
            title=title,
            initialdir=str(initial_dir),
        )
        root.destroy()

        if not selected:
            raise RuntimeError("No directory selected.")

        chosen_path = Path(selected).expanduser().resolve()
        print(f"Selected directory: {chosen_path}")
        if config_state is not None and key is not None:
            config_path, config = config_state
            _remember_last_dir(
                config_path, config, key, chosen_path, section=section
            )
        return chosen_path

    selected_paths: list[Path] = []
    current_initial = initial_dir
    while True:
        selected = filedialog.askdirectory(
            title=title,
            initialdir=str(current_initial),
        )
        if not selected:
            break

        chosen_path = Path(selected).expanduser().resolve()
        selected_paths.append(chosen_path)
        current_initial = chosen_path
        print(
            "Selected directory: "
            f"{chosen_path} (Cancel to finish multi-selection)"
        )

    root.destroy()

    if not selected_paths:
        raise RuntimeError("No directories selected.")

    if config_state is not None and key is not None:
        config_path, config = config_state
        _remember_last_dir(
            config_path, config, key, selected_paths[-1], section=section
        )
    return selected_paths


def ensure_directory_path(
    value: str | Path | None,
    *,
    key: str | None,
    title: str = "Select directory",
    default_dir: Path | None = None,
    start: Path | None = None,
) -> Path | None:
    """Return a directory path, prompting the user if value is missing.

    Missing values are None or strings that become empty after stripping.
    """
    if value is not None:
        normalized = str(value).strip()
        if normalized:
            return Path(normalized).expanduser()

    return pick_folder(
        key=key,
        title=title,
        default_dir=default_dir,
        start=start,
    )


def read_repo_config_value(
    key: str,
    filename: str = "file_dialog.ini",
    section: str = "paths",
    start: Path | None = None,
    prefer_cwd: bool = True,
) -> str | None:
    """Return the stored value for ``key`` in ``section`` of ``filename``."""
    config_path = get_config_path(filename, start=start, prefer_cwd=prefer_cwd)
    config = _load_config(config_path, section=section)
    return config[section].get(key)


def write_repo_config_value(
    key: str,
    value: str,
    filename: str = "file_dialog.ini",
    section: str = "paths",
    start: Path | None = None,
    prefer_cwd: bool = True,
) -> None:
    """Store ``value`` for ``key`` in ``section`` of ``filename``."""
    config_path = get_config_path(filename, start=start, prefer_cwd=prefer_cwd)
    config = _load_config(config_path, section=section)
    config[section][key] = value
    _save_config(config_path, config)
