// nn.mqh
// Універсальна проста NN-бібліотека для MQL5
// Використовує 1D плоскі масиви для ваг: index = i*in_size + j

// --- RANDOM BASELINE ДЛЯ SIGMOID ---
// Для сигмоїди вихід лежить у діапазоні [0..1].
// Тут ми навмисно НЕ використовуємо прогноз мережі,
// а генеруємо випадкові значення [0..1].
//
// Це дозволяє оцінити базову ймовірність "вгадування сигналу"
// (вище/нижче 0.5) без навчання.
// Якщо точність мережі не краща за цей рівень —
// модель фактично нічого не вчить.

#property strict

#include "inputs.mqh"
#define LAYERS       5
bool use_relu = false;   // true = ReLU, false = Sigmoid// релу чомусь не працює як очикувалось, навіть зависає після кількох епох

// Вказуємо розміри шарів (обов'язково перед include)
int layer_sizes[LAYERS] = {INPUT_SIZE, 256, 128, 64, OUTPUT_SIZE};

// (опціонально) задаємо dropout_rates сумісного розміру
double dropout_rates_local[LAYERS] = {0.0, 0.1, 0.05, 0.0, 0.0}; // вимкнено для діагностики


// Структура шару
struct Layer
  {
   double            weights[];  // плоска матриця: [out * in]
   double            biases[];
   double            outputs[];  // виходи шару (активації)
   double            deltas[];   // для backprop
   int               in_size;
   int               out_size;
  };

// Глобальний масив шарів (ініціалізується викликом InitializeNetwork)
Layer network_layers[];

// Параметри (можна змінити перед викликом InitializeNetwork)
double dropout_rates[]; // optional, можна передати розміри поза файлом


// Helpers: активації
double Sigmoid(double x) { return 1.0 / (1.0 + MathExp(-x)); }
double SigmoidDeriv(double y) { return y * (1.0 - y); } // y = sigmoid(x)

//+------------------------------------------------------------------+
//|                                                                  |
//+------------------------------------------------------------------+
double ReLU(double x) { return (x > 0.0 ? x : 0.0); }
double ReLUDeriv(double y) { return (y > 0.0 ? 1.0 : 0.0); } // y = ReLU(x)

// Ініціалізація мережі (викликай після того, як визначив LAYERS і layer_sizes[])
void InitializeNetwork(int seed = 42)
  {
   MathSrand(seed);
// Розмір масиву шарів = LAYERS - 1 (кожен шар між l і l+1 має ваги)
   ArrayResize(network_layers, LAYERS - 1);

   for(int l = 0; l < LAYERS - 1; l++)
     {
      int in_size  = layer_sizes[l];
      int out_size = layer_sizes[l + 1];

      network_layers[l].in_size  = in_size;
      network_layers[l].out_size = out_size;

      ArrayResize(network_layers[l].weights, out_size * in_size);
      ArrayResize(network_layers[l].biases, out_size);
      ArrayResize(network_layers[l].outputs, out_size);
      ArrayResize(network_layers[l].deltas, out_size);

      for(int i = 0; i < out_size; i++)
        {
         //network_layers[l].biases[i] = 0.0;
         network_layers[l].biases[i] =-0.1;

         for(int j = 0; j < in_size; j++)
           {
            int idx = i * in_size + j;
            // Ініціалізація невеликою випадковою величиною
            network_layers[l].weights[idx] = (MathRand() / 32767.0 - 0.5) * 0.2;
           }
        }
     }

// Якщо dropout_rates не існує або має неправильний розмір — створимо нульовий
   if(ArraySize(dropout_rates) != LAYERS)
     {
      ArrayResize(dropout_rates, LAYERS);
      for(int i=0;i<LAYERS;i++)
         dropout_rates[i] = 0.0;
     }
  }

// ApplyDropout — використовується лише під час тренування, inference викликає ForwardPass(..., false)
void ApplyDropout(double &layer[], double rate)
  {
   if(rate <= 0.0)
      return;
   int n = ArraySize(layer);
   for(int i = 0; i < n; i++)
     {
      double r = MathRand() / 32767.0;
      if(r < rate)
         layer[i] = 0.0;
      else
         layer[i] /= (1.0 - rate);
     }
  }

// ForwardPass: training==true => застосовується dropout, false => inference
void ForwardPass(const double &i_input[], bool training)
  {
   double prev[];
   ArrayCopy(prev, i_input);

   for(int l = 0; l < LAYERS - 1; l++)
     {
      int in_size  = network_layers[l].in_size;
      int out_size = network_layers[l].out_size;

      for(int i = 0; i < out_size; i++)
        {
         double sum = network_layers[l].biases[i];
         for(int j = 0; j < in_size; j++)
           {
            int idx = i * in_size + j;
            sum += prev[j] * network_layers[l].weights[idx];
           }

         if(use_relu)
            network_layers[l].outputs[i] = ReLU(sum);
         else
            network_layers[l].outputs[i] = Sigmoid(sum);
        }

      // Dropout тільки в тренуванні
      if(training && dropout_rates[l] != NULL && ArraySize(dropout_rates) == LAYERS)
         ApplyDropout(network_layers[l].outputs, dropout_rates[l + 1]);

      ArrayCopy(prev, network_layers[l].outputs);
     }
  }

// Backpropagation: очікуємо, що ForwardPass вже викликаний (в training режимі)
void Backpropagate(const double &target[])
  {
   int last = LAYERS - 2;

// Вихідний шар
   for(int i = 0; i < network_layers[last].out_size; i++)
     {
      double out = network_layers[last].outputs[i];
      double err = target[i] - out;
      network_layers[last].deltas[i] = err * (use_relu ? ReLUDeriv(out) : SigmoidDeriv(out));
     }

// Приховані шари (від останнього-1 до нульового)
   for(int l = last - 1; l >= 0; l--)
     {
      int out_size = network_layers[l].out_size;
      int next_out = network_layers[l + 1].out_size;

      for(int i = 0; i < out_size; i++)
        {
         double sum = 0.0;
         // для кожного нейрону в наступному шарі беремо weight[next][i]
         for(int j = 0; j < next_out; j++)
           {
            int idx = j * out_size + i; // weight of next layer neuron j connecting from this neuron i
            sum += network_layers[l + 1].weights[idx] * network_layers[l + 1].deltas[j];
           }
         double out = network_layers[l].outputs[i];
         network_layers[l].deltas[i] = sum * (use_relu ? ReLUDeriv(out) : SigmoidDeriv(out));
        }
     }
  }

// UpdateWeights: використовує learn_rate (передавати як double)
void UpdateWeights(const double &i_input[], double learn_rate)
  {
   double prev[];
   ArrayCopy(prev, i_input);

   for(int l = 0; l < LAYERS - 1; l++)
     {
      int in_size  = network_layers[l].in_size;
      int out_size = network_layers[l].out_size;

      for(int i = 0; i < out_size; i++)
        {
         for(int j = 0; j < in_size; j++)
           {
            int idx = i * in_size + j;
            double grad = network_layers[l].deltas[i] * prev[j];
            network_layers[l].weights[idx] += learn_rate * grad;
           }
         network_layers[l].biases[i] += learn_rate * network_layers[l].deltas[i];
        }

      ArrayCopy(prev, network_layers[l].outputs);
     }
  }

// Train: один крок тренування (forward(training), backprop, update)
void Train(double learn_rate, const double &i_input[], const double &target[])
  {
   ForwardPass(i_input, true);
   Backpropagate(target);
   UpdateWeights(i_input, learn_rate);
  }




// Predict (inference)
void Predict(const double &i_input[], double &output[])
  {
   ForwardPass(i_input, false);
   int last = LAYERS - 2;
   ArrayCopy(output, network_layers[last].outputs);
  }



//=== Головна функція навчання з контролем ===
void TotalTrainDia(double learn_rate,
                   double &all_inputs_arr[][/*INPUT_SIZE*/],
                   double &all_targets_arr[][/*OUTPUT_SIZE*/],
                   int dataset_size,
                   int input_size,
                   int output_size,
                   double &epoch_loss,
                   double &acc,
                   double &grad_min,
                   double &grad_mean,
                   double &grad_max,
                   double &grad_norm,
                   double &acc_rand)
  {
   if(dataset_size <= 0)
      return;

   int epoch = 0;
   int no_progress = 0;

   double loss_before = 0.0;
   double loss_after  = 0.0;
   double delta_loss  = 0.0;
   double delta_loss_summ = 0.0;
   double ave_delta_loss = 0.0;
   
   double acc_summ = 0.0;
   double acc_ave = 0.0;

   double best_loss = DBL_MAX;

   int epo_max = MAX_EPO;
   while(epoch < epo_max)
     {
      ShufleInpTarArrs(JoinedAllInputsArr,
                       JoinedAllTargetsArr,
                       RandomIndexesArr,
                       Inputs,
                       Targets,
                       extra_plus_inputs,
                       extra_plus_targets,
                       extra_minus_inputs,
                       extra_minus_targets);

      // === ДІАГНОСТИКА ДО НАВЧАННЯ ===
      Diagnostics(all_inputs_arr, all_targets_arr,
                  dataset_size, input_size, output_size,
                  loss_before, acc, grad_min, grad_mean, grad_max, grad_norm, acc_rand);

      // === НАВЧАННЯ (1 епоха) ===
      for(int n = 0; n < dataset_size; n++)
        {
         double i_input[];
         double i_target[];

         ArrayResize(i_input, input_size);
         ArrayResize(i_target, output_size);

         for(int j = 0; j < input_size; j++)
            i_input[j] = all_inputs_arr[n][j];
         for(int t = 0; t < output_size; t++)
            i_target[t] = all_targets_arr[n][t];

         Train(learn_rate, i_input, i_target);
        }

      // === ДІАГНОСТИКА ПІСЛЯ НАВЧАННЯ ===
      Diagnostics(all_inputs_arr, all_targets_arr,
                  dataset_size, input_size, output_size,
                  loss_after, acc, grad_min, grad_mean, grad_max, grad_norm, acc_rand);

      delta_loss = loss_before - loss_after;
      epoch_loss = loss_after;
      delta_loss_summ += delta_loss;
      ave_delta_loss = delta_loss_summ/(epoch + 1);
      
      acc_summ += acc;
      acc_ave = acc_summ / (epoch + 1);

      //// === КОРЕКЦІЯ LEARNING RATE ===
      //if(delta_loss < 0)                 // погіршення
      //   learn_rate *= 0.9;
      //else
      //   if(delta_loss < 0.00005)     // плато
      //      learn_rate *= 0.99;
      //   else
      //      if(delta_loss > 0.0001 && acc < 80)
      //         learn_rate *= 1.01;


      // обмеження
      learn_rate = MathMax(MIN_LEARNING_RATE,
                           MathMin(learn_rate, MAX_LEARNING_RATE));

      // === EARLY STOPPING ===
      if(loss_after < best_loss - 1e-5)
        {
         best_loss = loss_after;
         no_progress = 0;
        }
      else
        {
         no_progress++;
        }

      // === ЛОГ ===
      PrintFormat("Ep %d | ls=%.6f | Δls=%.6f | Δlsave=%.6f | ac=%.2f%% | acave=%.4f%% | lr=%.6f",
                  epoch, loss_after, delta_loss, ave_delta_loss, acc, acc_ave,  learn_rate);

      PrintFormat("Ep %d | gmi=%.6f | gme=%.6f | gma=%.6f | gno=%.6f",
                  epoch, grad_min, grad_mean, grad_max, grad_norm);

      //// === ВИХІД ===
      //if(no_progress >= 2 && acc > 90)
      //   break;
      //if(no_progress >= 3 && acc > 80)
      //   break;
      //if(no_progress >= 4 && acc > 67)
      //   break;
      //if(no_progress >= 5)
      //   break;

      epoch++;

     }
  }





///=== Діагностика: loss / acc / grad ===
void Diagnostics(double &all_inputs_arr[][/*INPUT_SIZE*/],
                 double &all_targets_arr[][/*OUTPUT_SIZE*/],
                 int dataset_size,
                 int input_size,
                 int output_size,
                 double &epoch_loss,
                 double &acc,
                 double &grad_min,
                 double &grad_mean,
                 double &grad_max,
                 double &grad_norm,
                 double &acc_rand)
  {
   epoch_loss = 0.0;

   grad_min  = DBL_MAX;
   grad_max  = 0.0;
   grad_mean = 0.0;
   grad_norm = 0.0;

   int correct_both = 0;
   int correct_both_rand = 0;

   double grad_sum = 0.0;
   double grad_sq_sum = 0.0;
   int grad_count = 0;

   for(int n = 0; n < dataset_size; n++)
     {
      double i_input[];
      double i_target[];
      double output[];

      ArrayResize(i_input, input_size);
      ArrayResize(i_target, output_size);
      ArrayResize(output, output_size);

      for(int j = 0; j < input_size; j++)
         i_input[j] = all_inputs_arr[n][j];
      for(int t = 0; t < output_size; t++)
         i_target[t] = all_targets_arr[n][t];

      // forward
      Predict(i_input, output);

      // loss + grad diagnostics
      double sample_loss = 0.0;

      for(int k = 0; k < output_size; k++)
        {
         double err = output[k] - i_target[k];

         // MSE
         sample_loss += err * err;

         // dL/dy for MSE
         double g = MathAbs(2.0 * err);

         grad_min = MathMin(grad_min, g);
         grad_max = MathMax(grad_max, g);

         grad_sum += g;
         grad_sq_sum += g * g;
         grad_count++;
        }

      epoch_loss += sample_loss / output_size;

      // accuracy (signal only)
      bool ok0 = (i_target[0] > 0.5) == (output[0] > 0.5);
      bool ok4 = (i_target[4] > 0.5) == (output[4] > 0.5);
      if(ok0 && ok4)
         correct_both++;

      // random baseline
      double rnd0 = Rand01();
      double rnd4 = 1.0 - rnd0;

      bool okr0 = (i_target[0] > 0.5) == (rnd0 > 0.5);
      bool okr4 = (i_target[4] > 0.5) == (rnd4 > 0.5);
      if(okr0 && okr4)
         correct_both_rand++;
     }

   epoch_loss /= dataset_size;

   if(grad_count > 0)
     {
      grad_mean = grad_sum / grad_count;
      grad_norm = MathSqrt(grad_sq_sum);
     }
   else
     {
      grad_mean = 0.0;
      grad_norm = 0.0;
     }

   acc      = 100.0 * correct_both / dataset_size;
   acc_rand = 100.0 * correct_both_rand / dataset_size;
  }


//+------------------------------------------------------------------+
//+------------------------------------------------------------------+
bool SaveNetwork(const string filename,
                 double &join_inputs[][INPUT_SIZE],
                 double &join_targets[][OUTPUT_SIZE])
  {
   int handle = FileOpen(filename, FILE_WRITE | FILE_BIN | FILE_COMMON);
   if(handle == INVALID_HANDLE)
     {
      Print("❌ SaveNetwork: cannot open file ", filename);
      return false;
     }

// ===== HEADER =====
   FileWriteString(handle, NN_SIGN, StringLen(NN_SIGN));
   FileWriteInteger(handle, LAYERS, INT_VALUE);
   FileWriteInteger(handle, use_relu ? 1 : 0, INT_VALUE);

// ===== ARCH =====
   for(int i = 0; i < LAYERS; i++)
      FileWriteInteger(handle, layer_sizes[i], INT_VALUE);

// ===== WEIGHTS =====
   for(int l = 0; l < LAYERS - 1; l++)
     {
      FileWriteInteger(handle, network_layers[l].in_size,  INT_VALUE);
      FileWriteInteger(handle, network_layers[l].out_size, INT_VALUE);

      int w_count = network_layers[l].in_size * network_layers[l].out_size;

      for(int i = 0; i < w_count; i++)
         FileWriteDouble(handle, network_layers[l].weights[i]);

      for(int i = 0; i < network_layers[l].out_size; i++)
         FileWriteDouble(handle, network_layers[l].biases[i]);
     }

// ===== MAIN DATASET =====
   for(int n = 0; n < MAX_TRAINING_SIZE * 3; n++)
      for(int j = 0; j < INPUT_SIZE; j++)
         FileWriteDouble(handle, join_inputs[n][j]);

   for(int n = 0; n < MAX_TRAINING_SIZE * 3; n++)
      for(int j = 0; j < OUTPUT_SIZE; j++)
         FileWriteDouble(handle, join_targets[n][j]);

// ===== Inputs / Targets =====
   for(int n = 0; n < MAX_TRAINING_SIZE; n++)
     {
      for(int j = 0; j < INPUT_SIZE; j++)
         FileWriteDouble(handle, Inputs[n][j]);

      for(int j = 0; j < OUTPUT_SIZE; j++)
         FileWriteDouble(handle, Targets[n][j]);
     }

// ===== EXTRA PLUS =====
   FileWriteInteger(handle, extra_plus_life_counter, INT_VALUE);
   FileWriteDouble(handle, old_extra_plus_delta);

   for(int i = 0; i < MAX_TRAINING_SIZE; i++)
     {
      FileWriteDouble(handle, extra_pluses[i]);

      for(int j = 0; j < INPUT_SIZE; j++)
         FileWriteDouble(handle, extra_plus_inputs[i][j]);

      for(int j = 0; j < OUTPUT_SIZE; j++)
         FileWriteDouble(handle, extra_plus_targets[i][j]);
     }

// ===== EXTRA MINUS =====
   FileWriteInteger(handle, extra_minus_life_counter, INT_VALUE);
   FileWriteDouble(handle, old_extra_minus_delta);

   for(int i = 0; i < MAX_TRAINING_SIZE; i++)
     {
      FileWriteDouble(handle, extra_minuses[i]);

      for(int j = 0; j < INPUT_SIZE; j++)
         FileWriteDouble(handle, extra_minus_inputs[i][j]);

      for(int j = 0; j < OUTPUT_SIZE; j++)
         FileWriteDouble(handle, extra_minus_targets[i][j]);
     }

   FileClose(handle);
   Print("✅ Network + datasets saved: ", filename);
   return true;
  }


//+------------------------------------------------------------------+
//+------------------------------------------------------------------+
bool LoadNetwork(const string filename,
                 double &join_inputs[][INPUT_SIZE],
                 double &join_targets[][OUTPUT_SIZE],
                 bool print_sample = true)
  {
   int handle = FileOpen(filename, FILE_READ | FILE_BIN | FILE_COMMON);
   if(handle == INVALID_HANDLE)
     {
      Print("⚠️ LoadNetwork: file not found");
      return false;
     }

// ===== HEADER =====
   string sign = FileReadString(handle, StringLen(NN_SIGN));
   if(sign != NN_SIGN)
     {
      Print("❌ LoadNetwork: wrong file signature");
      FileClose(handle);
      return false;
     }

   int file_layers = FileReadInteger(handle, INT_VALUE);
   int file_relu   = FileReadInteger(handle, INT_VALUE);

   if(file_layers != LAYERS)
     {
      FileClose(handle);
      return false;
     }

   for(int i = 0; i < LAYERS; i++)
      if(FileReadInteger(handle, INT_VALUE) != layer_sizes[i])
        {
         FileClose(handle);
         return false;
        }

   use_relu = (file_relu == 1);

// ===== WEIGHTS =====
   for(int l = 0; l < LAYERS - 1; l++)
     {
      int in_size  = FileReadInteger(handle, INT_VALUE);
      int out_size = FileReadInteger(handle, INT_VALUE);

      if(in_size != network_layers[l].in_size ||
         out_size != network_layers[l].out_size)
        {
         FileClose(handle);
         return false;
        }

      int w_count = in_size * out_size;

      for(int i = 0; i < w_count; i++)
         network_layers[l].weights[i] = FileReadDouble(handle);

      for(int i = 0; i < out_size; i++)
         network_layers[l].biases[i] = FileReadDouble(handle);
     }

// ===== MAIN DATASET =====
   ArrayResize(join_inputs, MAX_TRAINING_SIZE * 3);
   ArrayResize(join_targets, MAX_TRAINING_SIZE * 3);

   for(int n = 0; n < MAX_TRAINING_SIZE * 3; n++)
      for(int j = 0; j < INPUT_SIZE; j++)
         join_inputs[n][j] = FileReadDouble(handle);

   for(int n = 0; n < MAX_TRAINING_SIZE * 3; n++)
      for(int j = 0; j < OUTPUT_SIZE; j++)
         join_targets[n][j] = FileReadDouble(handle);

// ===== Inputs / Targets =====
   for(int i = 0; i < MAX_TRAINING_SIZE; i++)
     {
      for(int j = 0; j < INPUT_SIZE; j++)
         Inputs[i][j] = FileReadDouble(handle);

      for(int j = 0; j < OUTPUT_SIZE; j++)
         Targets[i][j] = FileReadDouble(handle);
     }

// ===== EXTRA PLUS =====
   extra_plus_life_counter = FileReadInteger(handle, INT_VALUE);
   old_extra_plus_delta    = FileReadDouble(handle);

   for(int i = 0; i < MAX_TRAINING_SIZE; i++)
     {
      extra_pluses[i] = FileReadDouble(handle);

      for(int j = 0; j < INPUT_SIZE; j++)
         extra_plus_inputs[i][j] = FileReadDouble(handle);

      for(int j = 0; j < OUTPUT_SIZE; j++)
         extra_plus_targets[i][j] = FileReadDouble(handle);
     }

// ===== EXTRA MINUS =====
   extra_minus_life_counter = FileReadInteger(handle, INT_VALUE);
   old_extra_minus_delta    = FileReadDouble(handle);

   for(int i = 0; i < MAX_TRAINING_SIZE; i++)
     {
      extra_minuses[i] = FileReadDouble(handle);

      for(int j = 0; j < INPUT_SIZE; j++)
         extra_minus_inputs[i][j] = FileReadDouble(handle);

      for(int j = 0; j < OUTPUT_SIZE; j++)
         extra_minus_targets[i][j] = FileReadDouble(handle);
     }

   FileClose(handle);

   if(print_sample)
      Print("📌 NN + DATASETS LOADED");

   return true;
  }



//+------------------------------------------------------------------+
void BatchNorm(double &layer_out[], int size, double &gamma[], double &beta[])
  {
   double mean = 0.0;
   double var = 0.0;
   double eps = 1e-8;

// обчислюємо середнє
   for(int i=0; i<size; i++)
      mean += layer_out[i];
   mean /= size;

// обчислюємо дисперсію
   for(int i=0; i<size; i++)
      var += (layer_out[i] - mean) * (layer_out[i] - mean);
   var /= size;

// нормалізація + масштаб і зсув
   for(int i=0; i<size; i++)
      layer_out[i] = gamma[i] * ((layer_out[i]-mean)/MathSqrt(var + eps)) + beta[i];
  }
//+------------------------------------------------------------------+

////=== Головна функція навчання з адаптацією ===
//void TotalTrainDia(double learn_rate,
//                   double &all_inputs_arr[][/*INPUT_SIZE*/],
//                   double &all_targets_arr[][/*OUTPUT_SIZE*/],
//                   int dataset_size,
//                   int input_size,
//                   int output_size,
//                   double &epoch_loss, double &acc, double &grad_mean)
//  {
//   if(dataset_size <= 0)
//      return;
//
//   int epoch = 0;
//   int step_with_min_delta = 0;
//   double prev_loss = 0.0;
//   double delta = 0.0;
//   int total_epochs = EPO;
//
//   while(epoch < total_epochs)
//     {
//
//      //робиться однин прямий прохід (предікт), далі обчислюються діагностичні параметри
//      Diagnostics(all_inputs_arr, all_targets_arr, dataset_size,
//                  input_size, output_size, epoch_loss, acc, grad_mean);
//
//      delta = MathAbs(epoch_loss - prev_loss);
//      prev_loss = epoch_loss;
//
//      // === АДАПТАЦІЯ НАВЧАННЯ ===
//      // Якщо градієнт надто малий — підвищуємо крок
//      if(grad_mean < 0.001)
//         learn_rate *= 1.2;
//      // Якщо зміна втрати дуже мала — зменшуємо крок
//      else
//        {
//
//         if(delta < 0.0003)
//           {
//            learn_rate *= 0.9;
//           }
//        }
//
//      if(delta < 0.00001)
//         step_with_min_delta++;
//      else
//         step_with_min_delta = 0;
//
//
//      // Поступове зменшення learning rate кожні 3 епох
//      if(epoch > 0 && epoch % 3 == 0)
//         learn_rate *= 0.9;
//
//      // Якщо навчання застопорилось — додаємо епохи
//      if(epoch == total_epochs - 1 && (delta > 0.0002 || acc < 67))
//        {
//         total_epochs += 5;
//         if(acc < 67)
//           {
//            learn_rate = MathMin(learn_rate * 2, LearningRate);
//           }
//         Print("🔁 Added 5 epochs (now ", total_epochs, ")");
//        }
//
//      // Вивід діагностики
//      PrintFormat("Epoch %d/%d | loss=%.6f | Δ=%.6f | acc=%.2f%% | lr=%.6f | grad=%.6f",
//                  epoch, total_epochs, epoch_loss, delta, acc, learn_rate, grad_mean);
//
//      // --- НАВЧАННЯ (оновлення ваг) ---
//      for(int n = 0; n < dataset_size; n++)
//        {
//         double i_input[];
//         double i_target[];
//
//         ArrayResize(i_input, input_size);
//         ArrayResize(i_target, output_size);
//
//         for(int j = 0; j < input_size; j++)
//            i_input[j]  = all_inputs_arr[n][j];
//         for(int t = 0; t < output_size; t++)
//            i_target[t] = all_targets_arr[n][t];
//
//         Train(learn_rate, i_input, i_target);
//        }
//
//      ShufleInpTarArrs(JoinedAllInputsArr,
//                       JoinedAllTargetsArr,
//                       RandomIndexesArr,
//                       Inputs,
//                       Targets,
//                       extra_plus_inputs,
//                       extra_plus_targets,
//                       extra_minus_inputs,
//                       extra_minus_targets);
//      epoch++;
//
//      if(step_with_min_delta >=2 && acc > 67)
//         break;
//      if(epoch >= MAX_EPO)
//         break;
//     }
//  }
//

/////=== Діагностична функція: обчислює втрату, точність і градієнт ===
//void Diagnostics(double &all_inputs_arr[][/*INPUT_SIZE*/],
//                 double &all_targets_arr[][/*OUTPUT_SIZE*/],
//                 int dataset_size, int input_size, int output_size,
//                 double &epoch_loss, double &acc, double &grad_mean)
//  {
//   epoch_loss = 0.0;
//   acc        = 0.0;
//   grad_mean  = 0.0;
//
//   double acc_0 = 0.0;      // точність для виходу [0]
//   double acc_4 = 0.0;      // точність для виходу [4]
//   double acc_both = 0.0;   // точність, коли обидва правильні
//
//   int correct_0 = 0;
//   int correct_4 = 0;
//   int correct_both = 0;
//   int grad_count = 0;
//   double grad_sum = 0.0;
//
//// --- головний цикл ---
//   for(int n = 0; n < dataset_size; n++)
//     {
//      double i_input[];
//      double i_target[];
//      double output[];
//      double output_error[];
//
//      ArrayResize(i_input, input_size);
//      ArrayResize(i_target, output_size);
//      ArrayResize(output, output_size);
//      ArrayResize(output_error, output_size);
//
//      for(int j = 0; j < input_size; j++)
//         i_input[j] = all_inputs_arr[n][j];
//      for(int t = 0; t < output_size; t++)
//         i_target[t] = all_targets_arr[n][t];
//
//      // --- прямий прохід ---
//      Predict(i_input, output);
//
//      // --- похибка виходу ---
//      for(int k = 0; k < output_size; k++)
//         output_error[k] = i_target[k] - output[k];
//
//      // --- середньоквадратична втрата ---
//      double sample_loss = 0.0;
//      for(int k = 0; k < output_size; k++)
//         sample_loss += MathPow(output_error[k], 2);
//      sample_loss /= output_size;
//      epoch_loss += sample_loss;
//
//      // --- підрахунок точності тільки для виходів 0 і 4 ---
//      bool target_0 = false, output_0 = false;
//      bool target_4 = false, output_4 = false;
//
//      if(output_size > 0)
//        {
//         target_0 = (i_target[0] > 0.5);
//         output_0 = (output[0] > 0.5);
//         if(target_0 == output_0)
//            correct_0++;
//        }
//
//      if(output_size > 4)
//        {
//         target_4 = (i_target[4] > 0.5);
//         output_4 = (output[4] > 0.5);
//         if(target_4 == output_4)
//            correct_4++;
//        }
//
//      if(output_size > 4)
//        {
//         if(target_0 == output_0 && target_4 == output_4)
//            correct_both++;
//        }
//
//      // --- середній модуль градієнта ---
//      for(int k = 0; k < output_size; k++)
//        {
//         grad_sum += MathAbs(output_error[k]);
//         grad_count++;
//        }
//     }

//// --- усереднення ---
//   epoch_loss /= dataset_size;
//   grad_mean = grad_count > 0 ? grad_sum / grad_count : 0.0;
//
//// --- розрахунок точності ---
//   acc_0    = 100.0 * correct_0    / dataset_size;
//   acc_4    = 100.0 * correct_4    / dataset_size;
//   acc_both = 100.0 * correct_both / dataset_size;
//   acc = acc_both; // основна метрика

//// --- вивід діагностики ---
//   PrintFormat("Diagnostics | loss=%.6f | grad=%.6f | acc0=%.2f%% | acc4=%.2f%% | accBoth=%.2f%%",
//               epoch_loss, grad_mean, acc_0, acc_4, acc_both);
//}
