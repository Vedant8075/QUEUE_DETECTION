from src.analytics.dataset_builder import build_dataset


def main():
    """Build second-level observations from the per-frame counting CSV."""
    build_dataset()


if __name__ == "__main__":
    main()
