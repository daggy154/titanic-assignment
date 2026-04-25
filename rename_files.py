import os

# Rename train file
old_train = r"C:\Users\HP\Documents\Titanic_Assignment\data\train (1).csv"
new_train = r"C:\Users\HP\Documents\Titanic_Assignment\data\train.csv"

if os.path.exists(old_train):
    os.rename(old_train, new_train)
    print("Renamed train (1).csv to train.csv")

# Rename test file  
old_test = r"C:\Users\HP\Documents\Titanic_Assignment\data\test (1).csv"
new_test = r"C:\Users\HP\Documents\Titanic_Assignment\data\test.csv"

if os.path.exists(old_test):
    os.rename(old_test, new_test)
    print("Renamed test (1).csv to test.csv")