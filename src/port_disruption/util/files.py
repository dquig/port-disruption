
def clean_filename(filename: str) -> str:
    return (
        filename
        .replace(" ", "-")
        .replace(".", "-")
        .replace("/", "-")
        .lower()
    )