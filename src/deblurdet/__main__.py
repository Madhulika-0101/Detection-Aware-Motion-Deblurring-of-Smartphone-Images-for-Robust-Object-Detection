from .cli import main  # Import the CLI entry-point function

if __name__ == "__main__":  # Run only when executed as `python -m deblurdet`
    raise SystemExit(main())  # Invoke main() and exit with its status code
