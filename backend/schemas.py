
import math

from pydantic import BaseModel, Field, field_validator


class CommitFeatureRequest(BaseModel):
    """
    Request containing precomputed hybrid model features.

    768 CodeBERT embeddings + 13 numerical features = 781.
    """

    features: list[float] = Field(
        ...,
        min_length=781,
        max_length=781,
        description="768 CodeBERT embeddings + 13 numerical features"
    )

    @field_validator("features")
    @classmethod
    def validate_features(cls, values):

        for value in values:
            if not math.isfinite(value):
                raise ValueError(
                    "Features cannot contain NaN or infinity"
                )

        return values


class GitCommitRequest(BaseModel):
    """
    Request for analyzing a Git commit directly.
    """

    repository_path: str = Field(
        ...,
        min_length=1,
        description="Path to a local Git repository"
    )

    commit_hash: str = Field(
        default="HEAD",
        min_length=1,
        description="Git commit SHA or reference"
    )

    @field_validator("repository_path", "commit_hash")
    @classmethod
    def validate_non_empty_strings(cls, value):

        value = value.strip()

        if not value:
            raise ValueError("Value cannot be empty")

        return value


class BatchGitCommitRequest(BaseModel):
    """
    Request for analyzing multiple Git commits
    from a single repository.
    """

    repository_path: str = Field(
        ...,
        min_length=1,
        description="Path to a local Git repository"
    )

    commit_hashes: list[str] = Field(
        ...,
        min_length=1,
        max_length=10,
        description="List of 1 to 10 Git commit hashes"
    )

    @field_validator("repository_path")
    @classmethod
    def validate_repository_path(cls, value):

        value = value.strip()

        if not value:
            raise ValueError(
                "Repository path cannot be empty"
            )

        return value

    @field_validator("commit_hashes")
    @classmethod
    def validate_commit_hashes(cls, values):

        cleaned_values = []

        for value in values:

            value = value.strip()

            if not value:
                raise ValueError(
                    "Commit hashes cannot contain empty values"
                )

            cleaned_values.append(value)

        if len(cleaned_values) != len(set(cleaned_values)):
            raise ValueError(
                "Duplicate commit hashes are not allowed"
            )

        return cleaned_values


class RepositorySummaryRequest(BaseModel):
    """
    Request for generating a repository-level risk summary.
    """

    repository_path: str = Field(
        ...,
        min_length=1,
        description="Path to a local Git repository"
    )

    max_commits: int = Field(
        default=20,
        ge=1,
        le=50,
        description="Maximum number of recent commits to analyze"
    )

    @field_validator("repository_path")
    @classmethod
    def validate_repository_path(cls, value):

        value = value.strip()

        if not value:
            raise ValueError("Repository path cannot be empty")

        return value
