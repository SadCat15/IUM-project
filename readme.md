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

# Uruchomienie wersji modułowej

Notebook `main.ipynb` pozostaje materiałem do analizy eksploracyjnej. Moduły `weather/` realizują przygotowanie danych, skalowanie, trening i predykcję. Nowy model przewiduje trzy wartości w kolejności TAVG, PRCP, SNWD. Należy korzystać z kompletu nowych artefaktów w `build/artifacts/` (stare pliki w katalogu głównym pochodzą z wcześniejszej wersji).

```bash
python -m pip install -r requirements.txt
python -m unittest discover -s tests -v
python -m weather.analysis --input warsaw.csv # opcjonalna eksploracja
python -m weather.data --input warsaw.csv
python -m weather.train --epochs 100 --lr 0.001 --batch-size 16 --seed 42
python -m weather.predict --date 2022-12-30 --prcp-prev 0 --snwd-prev 0 --tmax-prev 9.2 --tmin-prev 3.7
```

Trening zapisuje w `build/artifacts/` model PyTorch (`model_tempreg.pth`), oba dopasowane skalery (`normalizer.pkl`, `standarizer.pkl`) oraz `metrics.json` z MSE, MAE, metrykami poszczególnych wyjść i hiperparametrami. Predykcja zapisuje `build/prediction.json`. Data wejściowa oznacza dzień prognozy, pozostałe wartości dotyczą dnia poprzedniego.

## Docker

Przykład dla bash (np. na agencie Jenkins):

```bash
mkdir -p build
docker build -t weather-ium:local .
docker run --rm weather-ium:local
docker run --rm -v "$PWD/build:/app/build" weather-ium:local python -m weather.data
docker run --rm -v "$PWD/build:/app/build" weather-ium:local python -m weather.train --epochs 100
docker run --rm -v "$PWD/build:/app/build" weather-ium:local python -m weather.predict --date 2022-12-30 --prcp-prev 0 --snwd-prev 0 --tmax-prev 9.2 --tmin-prev 3.7
```

## Jenkins

Wymagany jest agent Linux z etykietą `docker`, dostępem do Docker Engine, Git oraz wtyczkami Pipeline i Copy Artifact. Utwórz dwa zadania typu Pipeline, wybierając Pipeline script from SCM oraz to samo repozytorium i gałąź.

- `weather-training` – ścieżka skryptu `Jenkinsfile.train`. Parametry EPOCHS, LEARNING_RATE, BATCH_SIZE, SEED. Testy są warunkiem wykonania przygotowania danych i treningu. Komplet czterech artefaktów pojawi się w archiwum danego buildu.
- `weather-prediction` – ścieżka skryptu `Jenkinsfile.predict`. Parametry TRAINING_JOB i TRAINING_BUILD wskazują źródłowy trening (pusty numer wybiera ostatni udany build). DATE, PRCP_PREV, SNWD_PREV, TMAX_PREV, TMIN_PREV definiują wejście. Wynik będzie widoczny w logu i w archiwum jako `build/prediction.json`.

W konfiguracji zadania treningowego zezwól zadaniu predykcji na kopiowanie artefaktów (Copy Artifact permission). Uruchom trening przed pierwszą predykcją.
