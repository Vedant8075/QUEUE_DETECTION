from src.analytics.dataset_builder import build_dataset


def main():
    """Build per-second queue, service, and camera-visible-footfall observations."""
    build_dataset()


if __name__ == "__main__":
    main()
