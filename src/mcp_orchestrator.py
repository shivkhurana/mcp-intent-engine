import os
import json
from .intent_model import IntentModel

class MCPOrchestrator:
    def __init__(self, model_dir='models', data_path='data/queries.json'):
        self.model_dir = model_dir
        self.data_path = data_path
        self.models = {}  # version: model_path
        self.current_model = None
        self.load_models()

    def load_models(self):
        if not os.path.exists(self.model_dir):
            os.makedirs(self.model_dir)
        # Assume models are saved as intent_model_v1, v2, etc.
        for item in os.listdir(self.model_dir):
            if item.startswith('intent_model_v'):
                version = item.split('_v')[-1]
                self.models[version] = os.path.join(self.model_dir, item)
        # Load the latest version
        if self.models:
            latest_version = max(self.models.keys(), key=int)
            self.load_model(latest_version)

    def train_new_model(self, version='1'):
        model = IntentModel()
        model_path = f'{self.model_dir}/intent_model_v{version}'
        model.fine_tune(self.data_path, save_path=model_path)
        self.models[version] = model_path
        self.current_model = model
        return version

    def load_model(self, version):
        if version in self.models:
            model_path = self.models[version]
            model = IntentModel()
            model.load(model_path)
            self.current_model = model
            return True
        return False

    def get_best_model(self):
        # For simplicity, return the latest
        if self.models:
            return max(self.models.keys(), key=int)
        return None

    def predict(self, query):
        if not self.current_model:
            # If no model, train one
            self.train_new_model()
        return self.current_model.predict(query)

    def deploy_model(self, version):
        # Basic deploy: set as current
        if self.load_model(version):
            print(f'Model version {version} deployed.')
            return True
        return False

    def retire_model(self, version):
        if version in self.models:
            # Remove from dict, but keep files
            del self.models[version]
            print(f'Model version {version} retired.')
            return True
        return False