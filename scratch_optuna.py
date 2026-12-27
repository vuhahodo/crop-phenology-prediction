import optuna

def objective(trial):
    print("Inside objective!")
    return 1.0

study = optuna.create_study()
study.optimize(objective, n_trials=2)
print("Best value:", study.best_value)
