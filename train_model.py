from __future__ import annotations

from rocketship.model import train_model


def main() -> None:
    result = train_model()
    print("Rocketship training complete")
    print(f"Model:     {result['model_path']}")
    print(f"Tracks:    {result['tracks']}")
    print(f"Segments:  {result.get('segments', 'n/a')}")
    print(f"Aug samples: {result.get('aug_samples', 'n/a')}")
    print(f"Genres:    {', '.join(result['genres'])}")
    acc = result.get("val_accuracy")
    if acc is None:
        print(result.get("val_note", ""))
    else:
        print(f"CV accuracy: {acc:.3f}")
        print(result.get("val_note", ""))


if __name__ == "__main__":
    main()
