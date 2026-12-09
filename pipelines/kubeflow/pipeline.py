
from kfp import compiler, dsl
from kfp.dsl import Dataset

from pipelines.kubeflow.components.evaluate_model import evaluate_model
from pipelines.kubeflow.components.prepare_data import prepare_data
from pipelines.kubeflow.components.train_model import train_model


@dsl.pipeline(
    name="predictive-maintenance-pipeline",
    description="AI4I machine failure prediction training pipeline",
)
def predictive_maintenance_pipeline(
    raw_dataset_uri: str,
    model_config_uri: str,
):
    dataset = dsl.importer(
        artifact_uri=raw_dataset_uri,
        artifact_class=Dataset,
        reimport=False,
    )

    config = dsl.importer(
        artifact_uri=model_config_uri,
        artifact_class=Dataset,
        reimport=False,
    )

    preparation_task = prepare_data(
        raw_dataset=dataset.output,
    )

    training_task = train_model(
        x_train=preparation_task.outputs["x_train"],
        y_train=preparation_task.outputs["y_train"],
        model_config=config.output,
    )

    evaluate_model(
        trained_model=training_task.outputs["trained_model"],
        x_test=preparation_task.outputs["x_test"],
        y_test=preparation_task.outputs["y_test"],
    )


if __name__ == "__main__":
    compiler.Compiler().compile(
        pipeline_func=predictive_maintenance_pipeline,
        package_path="pipelines/kubeflow/compiled_pipeline.yaml",
    )

    print("Kubeflow pipeline compiled successfully.")
