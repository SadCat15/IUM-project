# Instrukcja pobrania
1. Uruchom konsole
2. Wpisz
```bash
git clone git@github.com:SadCat15/SSN-projekt.git
```
3. Otworz w pycharm pobrany folder

# Instrukcja uruchomienia
1. Zainstaluj rzeczy z `requierments.txt`
2. Uruchom pierwszą komórkę z importami
3. znajdź komórkę w której pobierasz za pomcą pandasa dane z plików csv i od niej mozesz analizowąć, wcześniej jest głównie analiza i eksploracja danych 
```python
X_train = pd.read_csv("X_train.csv")  
y_train = pd.read_csv("y_train.csv")  
X_test = pd.read_csv("X_test.csv")  
y_test = pd.read_csv("y_test.csv")
```