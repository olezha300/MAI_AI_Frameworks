from ucimlrepo import fetch_ucirepo

ilpd_indian_liver_patient_dataset = fetch_ucirepo(id=225)

X = ilpd_indian_liver_patient_dataset.data.features
y = ilpd_indian_liver_patient_dataset.data.targets

print(ilpd_indian_liver_patient_dataset.metadata)

print(ilpd_indian_liver_patient_dataset.variables)
