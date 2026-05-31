import huggingface_hub as hf


def model_loader(repo_path: 'str', path: 'str'):
    hf.snapshot_download(
        repo_id=repo_path, 
        local_dir=path
    )


if __name__ == "__main__":
    """
    Load the model, only need to do it once.
    For the same model
    """

    # Only change if we want to try a different model. 
    model="microsoft/Phi-4-mini-instruct"
    path="models_phi4_mini"
    model_loader(model, path)
