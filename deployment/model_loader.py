from zenml.client import Client

def load_model():
    client = Client()

    artifact = client.get_artifact_version(
        "train_pipeline::train_model::output"
    )

    model = artifact.load()

    return model