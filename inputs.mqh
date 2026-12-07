//+------------------------------------------------------------------+
//|                                                     NN_11_BRIDGE |
//|                                  Copyright 2025, MetaQuotes Ltd. |
//|                                             https://www.mql5.com |
//+------------------------------------------------------------------+

//Файл логування → Відкрити спільну папку даних → Files → tick_log.csv
bool FIRST_LOAD = true;


input double    LOT         = 0.01;
input int       SLIPAGE     = 10;

input double    DEAL_COEF   = 1.2;


input double    MIN_LEARNING_RATE   = 0.00001;        // Мінімальна швидкість навчання
input double    MAX_LEARNING_RATE   = 0.016;           // Макксимальна швидкість навчання
input double    STEP_DOWN_L_RATE    = 10000;          // Швидкість зменшення видкості навчання залежно від кількості свічок
input int       TRAINING_PERIOD     = 1440;
input int       EPO                 = 5;
input int       MAX_EPO             = 10;

input int       MAX_LIFE_EXTRA_DELTA = 12;



input int       SHIFTED_NEWS_TIME            = 7200;

input double    DELTA_FOR_TRAIN_BUY_SELL     = 0.00050;   //Додаємо дельту до різниці щоб бути точно впевненим, що покупка або продаж для формування правдивої інформації для навчання

input int       ATR_PERIOD = 7;

input int       ADX_PERIOD = 12;

input int       MACD_FMA = 8;
input int       MACD_SMA = 14;
input int       MACD_PERIOD = 9;




//=== Для роботи з новинами ===//
//_____________________________________________________
#define NUM_NEWS     350
MqlCalendarValue     AllNewsValuesArr[];                          //--- масив структур для зберігання усіх даних новин (навчальна вибірка)
string               FileNameNewses    = "news_US_EU_12.bin";
datetime             ShiftedNewsTime   = SHIFTED_NEWS_TIME * 60;
int                  ForecastNewsIndex = 0;
int                  OldNewsIndex      = 0;

// Масиви значень
ulong  NewsIdsArr[NUM_NEWS] = {0};
double NewsForecastArr[NUM_NEWS];
double NewsPreviousArr[NUM_NEWS];
double NewsActualArr[NUM_NEWS];
double NewsMonthArr[NUM_NEWS];
double NewsDayOfWArr[NUM_NEWS];
double NewsHourArr[NUM_NEWS];
double NewsMinuteArr[NUM_NEWS];
double NewsDayArr[NUM_NEWS];

// Масиви для нормалізації за event_id
double MinActualArr[NUM_NEWS];
double MaxActualArr[NUM_NEWS];


//=== Буфери для пошуку максимумів/мінімумів ===//
//___________________________________________________
#define NUM_PERIODS 15 // це періоди для визначення максимумів і мінімумів
int PeriodsMaxMinArr[NUM_PERIODS] = {15, 30, 60, 240, 480, 960, 1440, 2880, 7200, 14400, 28800, 57600, 115200, 230400, 328000};
double TimeForMaxArr[NUM_PERIODS][5]; // Для кожного періоду: [місяць, день тижня, година, хвилина, день місяця]
double TimeForMinArr[NUM_PERIODS][5];
double Times_5Arr[5];

double MaxValuesArr[NUM_PERIODS];
double MinValuesArr[NUM_PERIODS];

int MaxCountersArr[NUM_PERIODS] = {0}; //зберігає номер місця у періоді максимальної ціни періоду, для зменьшення пошуків по всьому періоду
int MinCountersArr[NUM_PERIODS] = {0};

//=== Дані для роботи з НН ===//
//_____________________________________________________
#define NN_SIGN "FileWightsNN"
string FileWightsNN = "nn_256_128_64.bin";

//=== Candels ===//
//___________________________________________________
#define OHLCV_SIZE 5                        // OHLCV
#define NUM_OF_CANDELS 12                   // кількість свічок
#define NUM_OF_PERIODS 9                    // m1 m5 ... MN

// Кількість вхідних показників кожного таймфрейму ( (OHLCV + indicators) * candels * Periods)  = (5 + 3)*12*9 = 864
// новини 350 * 8 = 2800
// 5 поточний час(місяць, деньтижні, година, хвилина, день місяця) = 5
// NUM_PERIODS * 2 (кількість періодів для максимумів і мінімумів) = 30
// NUM_PERIODS * 2 (для мін і макс) * 5(місяць, деньтижні, година, хвилина, день місяця) = 150
// 1 (ACCOUNT_EQUITY)  =  1
// 1(LearningRate)  = 1
// total = 3896

#define INPUT_SIZE 4000
#define OUTPUT_SIZE 8            // сила сигналу на купівлю, сл, тп, експірація і те саме на продаж
#define TRUE_OUTPUT_PERIOD 24   // Період (кількість останніх свічок), в якому буде шукатися правильна відповідь


//=== For saving training data ===//
//______________________________________________________________

#define MAX_TRAINING_SIZE 360  // або менше, якщо мало пам’яті


double Inputs[MAX_TRAINING_SIZE][INPUT_SIZE];
double Targets[MAX_TRAINING_SIZE][OUTPUT_SIZE];


//для найяскравіших прикладів (з найбільшими дельта змінами)
double extra_plus_inputs[MAX_TRAINING_SIZE][INPUT_SIZE];
double extra_plus_targets[MAX_TRAINING_SIZE][OUTPUT_SIZE];
double extra_pluses[MAX_TRAINING_SIZE];
int    extra_plus_life_counter = 0;
double old_extra_plus_delta = 0;

double extra_minus_inputs[MAX_TRAINING_SIZE][INPUT_SIZE];
double extra_minus_targets[MAX_TRAINING_SIZE][OUTPUT_SIZE];
double extra_minuses[MAX_TRAINING_SIZE];
int    extra_minus_life_counter = 0;
double old_extra_minus_delta = 0;


double JoinedAllInputsArr[MAX_TRAINING_SIZE * 3][INPUT_SIZE];
double JoinedAllTargetsArr[MAX_TRAINING_SIZE * 3][OUTPUT_SIZE];
int RandomIndexesArr[MAX_TRAINING_SIZE * 3];


int dataset_size_inp = 0;  // скільки реально накопичено, поточний розмір
int dataset_size_tar = 0;  // скільки реально накопичено, поточний розмір

// Масив вхідних даних для одного разу, дані які зчитуються, передаються моделі - з моделі прогноз
// такі масиви данних для навчання зберігається у інший масив
double InPutArr[INPUT_SIZE];

// Матриця вихідних даних
double Predictions[OUTPUT_SIZE]; // передбачення
double TrueOutArr[OUTPUT_SIZE];  // вихідні дані для тренування




//=== equity ===//
//___________________________________________________
double CurEquity     = 0;      // Поточні активи (еквіті)
double OldEquity     = 0;
double min_equity = DBL_MAX, max_equity = DBL_MIN;


//=== LR ===//
//___________________________________________________
double      LearningRate = MAX_LEARNING_RATE;


// --- ДІАГНОСТИКА ЕПОХИ ---
double EpochLoss = 0.0;
double Acc = 0.0;
double GradMin = DBL_MAX;
double GradMean = 0.0;
double GradMax = 0.0;
double GradNorm = 0.0;
double AccRand = 0.0;
double AccAve = 0.0;


//=== Індикатори ===//
//___________________________________________________
int adx_handle_arr[NUM_OF_PERIODS];
int atr_handle_arr[NUM_OF_PERIODS];
int macd_handle_arr[NUM_OF_PERIODS];

// Масиви для збереження останніх значень індикаторів
double last_adx_arr[NUM_OF_PERIODS];
double last_atr_arr[NUM_OF_PERIODS];
double last_macd_arr[NUM_OF_PERIODS];
double last_macd_signal_arr[NUM_OF_PERIODS];

// Час останньої обробленої свічки для кожного таймфрейму
datetime last_candle_time_arr[NUM_OF_PERIODS] = {0};

double atr_min = DBL_MAX;
double atr_max = 0;

double adx_min = DBL_MAX;
double adx_max = 0;

double macd_min = DBL_MAX;
double macd_max = 0;

double macd_signal_min = DBL_MAX;
double macd_signal_max = 0;




//=== Інші параметри === //
//_________________________________________________________
double      Ask = 0;
double      Bid = 0;
double      Spread = 0;
int         ticks_counter = 0;
datetime    old_bar_time = 0;
int     TicksFromStartTrade = 0;

double delta_plus = 0; //Для зберігання  поточного значення
double delta_minus = 0;

double      Signal = 0;
double      SL = 0;
double      TP = 0;
int         Expiration = 1;

double      S_Signal = 0;
double      S_SL = 0;
double      S_TP = 0;
int         S_Expiration = 1;

double      Lot = LOT;
int         Slipage = SLIPAGE;
bool IS_BUY = 0;
bool IS_SELL = 0;

int ExtraArsSize = 0;

// Для нормалізації
//+------------------------------------------------------------------+
double sl_min = DBL_MAX, sl_max = DBL_MIN;
double tp_min = DBL_MAX, tp_max = DBL_MIN;
double exp_min = DBL_MAX, exp_max = DBL_MIN;

double s_sl_min = DBL_MAX, s_sl_max = DBL_MIN;
double s_tp_min = DBL_MAX, s_tp_max = DBL_MIN;
double s_exp_min = DBL_MAX, s_exp_max = DBL_MIN;

double vol_min = DBL_MAX, vol_max = DBL_MIN;
//+------------------------------------------------------------------+
