from pydantic import BaseModel

BaseModel.model_config = {
    "protected_namespaces": ()
}