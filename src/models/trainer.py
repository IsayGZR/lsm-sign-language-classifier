import torch
import torch.nn as nn
import mlflow
import mlflow.pytorch
from sklearn.metrics import classification_report, f1_score
import time
import copy


class Trainer:
    """Entrena modelos y trackea con MLflow."""

    def __init__(self, model, train_loader, val_loader, class_names,
                 lr=0.001, device='cpu'):
        self.model = model.to(device)
        self.train_loader = train_loader
        self.val_loader = val_loader
        self.class_names = class_names
        self.device = device
        self.criterion = nn.CrossEntropyLoss()
        self.optimizer = torch.optim.Adam(
            filter(lambda p: p.requires_grad, model.parameters()),
            lr=lr
        )
        self.scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
            self.optimizer, mode='min', patience=3, factor=0.5
        )

    def train_epoch(self):
        """Entrena una época."""
        self.model.train()
        running_loss = 0.0
        correct = 0
        total = 0

        for images, labels in self.train_loader:
            images, labels = images.to(self.device), labels.to(self.device)

            self.optimizer.zero_grad()
            outputs = self.model(images)
            loss = self.criterion(outputs, labels)
            loss.backward()
            self.optimizer.step()

            running_loss += loss.item()
            _, predicted = torch.max(outputs, 1)
            total += labels.size(0)
            correct += (predicted == labels).sum().item()

        epoch_loss = running_loss / len(self.train_loader)
        epoch_acc = correct / total
        return epoch_loss, epoch_acc

    def validate(self):
        """Evalúa en validación."""
        self.model.eval()
        running_loss = 0.0
        correct = 0
        total = 0
        all_preds = []
        all_labels = []

        with torch.no_grad():
            for images, labels in self.val_loader:
                images, labels = images.to(self.device), labels.to(self.device)

                outputs = self.model(images)
                loss = self.criterion(outputs, labels)

                running_loss += loss.item()
                _, predicted = torch.max(outputs, 1)
                total += labels.size(0)
                correct += (predicted == labels).sum().item()

                all_preds.extend(predicted.cpu().numpy())
                all_labels.extend(labels.cpu().numpy())

        val_loss = running_loss / len(self.val_loader)
        val_acc = correct / total
        f1 = f1_score(all_labels, all_preds, average='weighted')

        return val_loss, val_acc, f1, all_preds, all_labels

    def train(self, model_name, epochs=15):
        """Entrenamiento completo con MLflow tracking."""
        best_val_acc = 0.0
        best_model_state = None

        with mlflow.start_run(run_name=model_name):
            # Log de parámetros
            mlflow.log_param("model_name", model_name)
            mlflow.log_param("epochs", epochs)
            mlflow.log_param("learning_rate", self.optimizer.param_groups[0]['lr'])
            mlflow.log_param("batch_size", self.train_loader.batch_size)
            mlflow.log_param("num_classes", len(self.class_names))
            mlflow.log_param("train_samples", len(self.train_loader.dataset))
            mlflow.log_param("val_samples", len(self.val_loader.dataset))

            start_time = time.time()

            for epoch in range(epochs):
                train_loss, train_acc = self.train_epoch()
                val_loss, val_acc, f1, preds, labels = self.validate()

                self.scheduler.step(val_loss)

                # Log de métricas por época
                mlflow.log_metric("train_loss", train_loss, step=epoch)
                mlflow.log_metric("train_acc", train_acc, step=epoch)
                mlflow.log_metric("val_loss", val_loss, step=epoch)
                mlflow.log_metric("val_acc", val_acc, step=epoch)
                mlflow.log_metric("val_f1", f1, step=epoch)

                print(f"Epoch {epoch+1}/{epochs} | "
                      f"Train Loss: {train_loss:.4f} | Train Acc: {train_acc:.4f} | "
                      f"Val Loss: {val_loss:.4f} | Val Acc: {val_acc:.4f} | F1: {f1:.4f}")

                # Guardar mejor modelo
                if val_acc > best_val_acc:
                    best_val_acc = val_acc
                    best_model_state = copy.deepcopy(self.model.state_dict())

            training_time = time.time() - start_time

            # Log métricas finales
            mlflow.log_metric("best_val_acc", best_val_acc)
            mlflow.log_metric("training_time_seconds", training_time)

            # Restaurar mejor modelo y loggearlo
            self.model.load_state_dict(best_model_state)
            mlflow.pytorch.log_model(self.model, "model")

            # Classification report
            _, _, _, final_preds, final_labels = self.validate()
            report = classification_report(
                final_labels, final_preds,
                target_names=self.class_names,
                output_dict=False
            )
            mlflow.log_text(report, "classification_report.txt")

            print(f"\n{'='*50}")
            print(f"Modelo: {model_name}")
            print(f"Mejor Val Accuracy: {best_val_acc:.4f}")
            print(f"Tiempo: {training_time:.1f}s")
            print(f"{'='*50}\n")

        return best_val_acc, best_model_state