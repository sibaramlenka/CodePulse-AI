
import re
import subprocess
from datetime import datetime, timezone


# --------------------------------------------------
# 1. GIT COMMAND CONFIGURATION
# --------------------------------------------------

GIT_COMMAND_TIMEOUT = 30


# --------------------------------------------------
# 2. GIT COMMAND EXECUTION
# --------------------------------------------------

def run_git_command(repository_path: str, command: list[str]) -> str:
    """
    Execute a Git command inside the specified repository.

    Commands are stopped if they exceed the configured timeout.
    """

    try:
        result = subprocess.run(
            ["git", "-C", repository_path] + command,
            capture_output=True,
            text=True,
            errors="replace",
            check=True,
            timeout=GIT_COMMAND_TIMEOUT
        )

        return result.stdout.strip()

    except subprocess.TimeoutExpired as exc:

        raise TimeoutError(
            f"Git command exceeded the {GIT_COMMAND_TIMEOUT}-second timeout."
        ) from exc


# --------------------------------------------------
# 2.1 GIT REPOSITORY VALIDATION
# --------------------------------------------------

def is_git_repository(repository_path: str) -> bool:
    """
    Check whether a directory is a valid Git working tree.

    Supports normal Git repositories and Git worktrees.
    Allows timeout errors to propagate to the API.
    """

    try:
        result = run_git_command(
            repository_path,
            ["rev-parse", "--is-inside-work-tree"]
        )

        return result.strip().lower() == "true"

    except TimeoutError:
        # Do not convert timeouts into invalid repositories.
        raise

    except (subprocess.CalledProcessError, OSError):
        return False

# --------------------------------------------------
# 3. BASIC COMMIT INFORMATION
# --------------------------------------------------

def extract_commit_message(repository_path: str, commit_hash: str) -> str:

    return run_git_command(
        repository_path,
        ["show", "-s", "--format=%s", commit_hash]
    )


def extract_commit_author(repository_path: str, commit_hash: str) -> str:

    return run_git_command(
        repository_path,
        ["show", "-s", "--format=%an", commit_hash]
    )


def extract_commit_author_email(repository_path: str, commit_hash: str) -> str:

    return run_git_command(
        repository_path,
        ["show", "-s", "--format=%ae", commit_hash]
    )


def extract_commit_timestamp(repository_path: str, commit_hash: str) -> int:

    timestamp = run_git_command(
        repository_path,
        ["show", "-s", "--format=%at", commit_hash]
    )

    return int(timestamp)


# --------------------------------------------------
# 4. COMMIT TIME FEATURES
# --------------------------------------------------

def extract_commit_time_features(timestamp: int) -> dict:

    commit_time = datetime.fromtimestamp(
        timestamp,
        tz=timezone.utc
    )

    return {
        "commit_hour": commit_time.hour,
        "commit_day": commit_time.weekday()
    }


# --------------------------------------------------
# 5. GIT DIFF COMMAND
# --------------------------------------------------

def get_commit_diff_command(
    repository_path: str,
    commit_hash: str,
    diff_options: list[str]
) -> list[str]:

    parent_output = run_git_command(
        repository_path,
        ["rev-list", "--parents", "-n", "1", commit_hash]
    )

    commit_parts = parent_output.split()

    if len(commit_parts) > 1:

        return [
            "diff",
            *diff_options,
            f"{commit_hash}^",
            commit_hash
        ]

    return [
        "diff-tree",
        "--no-commit-id",
        "--root",
        *diff_options,
        "-r",
        commit_hash
    ]


# --------------------------------------------------
# 6. COMMIT STATISTICS
# --------------------------------------------------

def extract_commit_statistics(
    repository_path: str,
    commit_hash: str
) -> dict:

    command = get_commit_diff_command(
        repository_path,
        commit_hash,
        ["--no-ext-diff", "--unified=0"]
    )

    output = run_git_command(repository_path, command)

    lines_added = 0
    lines_deleted = 0

    for line in output.splitlines():

        if line.startswith("+++") or line.startswith("---"):
            continue

        if line.startswith("+"):
            lines_added += 1

        elif line.startswith("-"):
            lines_deleted += 1

    changed_files = extract_changed_files(
        repository_path,
        commit_hash
    )

    return {
        "lines_added": lines_added,
        "lines_deleted": lines_deleted,
        "files_changed": len(changed_files)
    }


# --------------------------------------------------
# 7. DIFF HUNK COUNT
# --------------------------------------------------

def extract_hunk_count(
    repository_path: str,
    commit_hash: str
) -> int:

    command = get_commit_diff_command(
        repository_path,
        commit_hash,
        ["--no-ext-diff", "--unified=0"]
    )

    output = run_git_command(repository_path, command)

    hunk_pattern = re.compile(
        r"^@@ -(\d+)(?:,(\d+))? \+(\d+)(?:,(\d+))? @@",
        re.MULTILINE
    )

    return len(hunk_pattern.findall(output))


# --------------------------------------------------
# 8. CHANGED FILES
# --------------------------------------------------

def extract_changed_files(
    repository_path: str,
    commit_hash: str
) -> list[str]:

    command = get_commit_diff_command(
        repository_path,
        commit_hash,
        ["--name-only"]
    )

    output = run_git_command(repository_path, command)

    return [
        filename
        for filename in output.splitlines()
        if filename.strip()
    ]


# --------------------------------------------------
# 9. FILE EXTENSION FEATURES
# --------------------------------------------------

def extract_file_extensions(changed_files: list[str]) -> list[str]:

    extensions = {
        filename.rsplit("/", 1)[-1].rsplit(".", 1)[-1]
        if "." in filename.rsplit("/", 1)[-1]
        else ""
        for filename in changed_files
    }

    return sorted(extensions)


# --------------------------------------------------
# 10. DIRECTORY COUNT
# --------------------------------------------------

def extract_directory_count(changed_files: list[str]) -> int:

    directories = {
        filename.rsplit("/", 1)[0]
        if "/" in filename
        else ""
        for filename in changed_files
    }

    return len(directories)


# --------------------------------------------------
# 11. TEST FILE RATIO
# --------------------------------------------------

def extract_test_file_ratio(changed_files: list[str]) -> float:

    if not changed_files:
        return 0.0

    test_pattern = re.compile(
        r"(^|/)(tests?|spec|__tests__|testing)(/|$)"
        r"|[._-](test|spec)\."
        r"|_test\.go$",
        re.IGNORECASE
    )

    test_files = [
        filename
        for filename in changed_files
        if test_pattern.search(filename)
    ]

    return len(test_files) / len(changed_files)


# --------------------------------------------------
# 12. COMMIT MESSAGE FEATURES
# --------------------------------------------------

def extract_message_length(commit_message: str) -> int:

    return len(commit_message)


def extract_message_reference(commit_message: str) -> int:

    pattern = r"#\d+"

    return int(bool(re.search(pattern, commit_message)))


# --------------------------------------------------
# 13. AUTHOR HISTORY FEATURES
# --------------------------------------------------

def extract_author_history_features(
    repository_path: str,
    commit_hash: str,
    author_email: str,
    timestamp: int
) -> dict:
    """
    Calculate author history using Git author email.

    Commits are processed in chronological order.

    a_prior_n = number of earlier commits by the author
    a_days = days since the author's first earlier commit
    """

    # Resolve HEAD, branch names or abbreviated hashes
    # into the full commit hash.

    commit_hash = run_git_command(
        repository_path,
        [
            "rev-parse",
            "--verify",
            "--end-of-options",
            f"{commit_hash}^{{commit}}"
        ]
    )

    output = run_git_command(
        repository_path,
        [
            "log",
            "--all",
            "--no-merges",
            "--format=%H%x09%at%x09%ae"
        ]
    )

    commits = []

    for line in output.splitlines():

        if not line:
            continue

        parts = line.split("\t", 2)

        if len(parts) != 3:
            continue

        sha, commit_timestamp, commit_email = parts

        commits.append({
            "sha": sha,
            "timestamp": int(commit_timestamp),
            "email": commit_email
        })

    # Match original chronological processing.
    commits.sort(key=lambda item: item["timestamp"])

    previous_commits = []
    target_found = False

    for commit in commits:

        if commit["sha"] == commit_hash:
            target_found = True
            break

        if commit["email"] == author_email:
            previous_commits.append(commit["timestamp"])

    if not target_found:

        raise ValueError(
            f"Commit {commit_hash} was not found in the "
            "repository's non-merge commit history."
        )

    a_prior_n = len(previous_commits)

    if previous_commits:

        first_commit_timestamp = previous_commits[0]

        a_days = (
            timestamp - first_commit_timestamp
        ) / 86400

    else:
        a_days = 0.0

    return {
        "a_prior_n": a_prior_n,
        "a_days": a_days
    }


# --------------------------------------------------
# 14. COMPLETE NUMERICAL FEATURE EXTRACTION
# --------------------------------------------------

def extract_numerical_features(
    repository_path: str,
    commit_hash: str
) -> dict:
    """
    Collect the 13 raw numerical features expected by CodePulse AI.

    Log transformations and model feature ordering are
    handled separately by feature_preprocessor.py.
    """

    message = extract_commit_message(
        repository_path,
        commit_hash
    )

    author_email = extract_commit_author_email(
        repository_path,
        commit_hash
    )

    timestamp = extract_commit_timestamp(
        repository_path,
        commit_hash
    )

    statistics = extract_commit_statistics(
        repository_path,
        commit_hash
    )

    changed_files = extract_changed_files(
        repository_path,
        commit_hash
    )

    extensions = extract_file_extensions(changed_files)

    directory_count = extract_directory_count(changed_files)

    test_ratio = extract_test_file_ratio(changed_files)

    hunk_count = extract_hunk_count(
        repository_path,
        commit_hash
    )

    time_features = extract_commit_time_features(timestamp)

    author_features = extract_author_history_features(
        repository_path,
        commit_hash,
        author_email,
        timestamp
    )

    return {
        "nfiles": statistics["files_changed"],
        "la": statistics["lines_added"],
        "ld": statistics["lines_deleted"],
        "hunks": hunk_count,
        "ndirs": directory_count,
        "nexts": len(extensions),
        "test_ratio": test_ratio,
        "a_prior_n": author_features["a_prior_n"],
        "a_days": author_features["a_days"],
        "msg_len": extract_message_length(message),
        "msg_ref": extract_message_reference(message),
        "commit_hour": time_features["commit_hour"],
        "commit_day": time_features["commit_day"]
    }


# --------------------------------------------------
# 15. TESTING
# --------------------------------------------------

if __name__ == "__main__":

    repository_path = "."
    commit_hash = "HEAD"

    print("\nCODEPULSE AI - GIT FEATURE EXTRACTION")
    print("====================================")

    features = extract_numerical_features(
        repository_path,
        commit_hash
    )

    print("\nEXTRACTED NUMERICAL FEATURES")
    print("============================")

    for feature_name, feature_value in features.items():
        print(f"{feature_name}: {feature_value}")

    print("\nFEATURE COUNT")
    print("=============")
    print("Total features:", len(features))

    sample_files = [
        "tests/test_model.py",
        "src/model.py",
        "src/model_test.py",
        "src/app.js",
        "src/model.spec.js"
    ]

    print("\nTEST FILE RATIO VALIDATION")
    print("=========================")
    print("Expected sample ratio: 0.6")
    print(
        "Actual sample ratio:",
        extract_test_file_ratio(sample_files)
    )

    directory_samples = [
        "src/models/model.py",
        "src/utils/helper.py",
        "README.md"
    ]

    print("\nDIRECTORY COUNT VALIDATION")
    print("=========================")
    print("Expected: 3")
    print(
        "Actual:",
        extract_directory_count(directory_samples)
    )

    extension_samples = [
        "src/model.py",
        "src/helper.py",
        "README.md",
        "src/config.JSON",
        "Dockerfile"
    ]

    print("\nFILE EXTENSION VALIDATION")
    print("========================")
    print("Expected: ['', 'JSON', 'md', 'py']")
    print(
        "Actual:",
        extract_file_extensions(extension_samples)
    )
