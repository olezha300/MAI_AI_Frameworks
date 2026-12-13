from ucimlrepo import fetch_ucirepo

servo = fetch_ucirepo(id=87)

X = servo.data.features
y = servo.data.targets

print(servo.metadata)

print(servo.variables)

print(X.describe())
