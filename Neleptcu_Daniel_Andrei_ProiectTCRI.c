//Neleptcu Daniel-Andrei, Proiect TCRI
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <math.h>
#include <time.h>
#include <float.h>
#include <omp.h>

#define MAX_DEPTH (8)
#define MIN_SAMPLES_SPLIT (5)
#define NUMBER_OF_TREES (1000)
#define K_FEATURES_SQRT (0)
#define MAX_LINE_LENGTH (2048)
#define DOUBLE_RAND_R_MAX (2147483647.0)
#define TEST_SIZE (0.9)
#define FILENAME "high_diamond_ranked_10min.csv"

struct Dataset
{
    double *f_values_array;
    char **f_names;
    int *f_labels;
    int nof_rows;
    int nof_cols;
};
typedef struct Dataset Dataset;

struct Node
{
    int is_leaf_node;
    int predicted_type;
    int f_index;
    double threshold;
    struct Node *left;
    struct Node *right;
};
typedef struct Node Node;

// Random forest in care split-urile se fac aleator
struct ExtraTrees
{
    Node **trees;
    int nof_trees;
};
typedef struct ExtraTrees ExtraTrees;

typedef struct
{
    //Indicatori performanta
    double accuracy;
    double precision;
    double recall;
    double f1_score;
    double specificity;
    double time_taken;

    // Valorile pentru matricea de confuzie
    int TP;
    int TN;
    int FP;
    int FN;
} RunResult;

// srand nu e thread safe
// rand_r are urmatoarea implementare:
// https://codebrowser.dev/glibc/glibc/stdlib/rand_r.c.html
int rand_r(unsigned int *seed)
{
    unsigned int next = *seed;
    int result;
    next *= 1103515245;
    next += 12345;
    result = (unsigned int)(next / 65536) % 2048;

    next *= 1103515245;
    next += 12345;
    result <<= 10;
    result ^= (unsigned int)(next / 65536) % 1024;

    next *= 1103515245;
    next += 12345;
    result <<= 10;
    result ^= (unsigned int)(next / 65536) % 1024;

    *seed = next;

    if (result > 0)
    {
        return result;
    }
    return -result;
}

double double_rand_r(double min, double max, unsigned int *seed)
{
    double normalized = (double)rand_r(seed) / DOUBLE_RAND_R_MAX;
    return min + normalized * (max - min);
}

int is_redundant_feature(int csv_column_index)
{
    switch (csv_column_index)
    {
        // Cateva feature-uri de la echipa inamica sunt fix inversul celor de la echipa adversa.
        case 19: case 20: case 23: case 24: case 25: case 36: case 37: case 38: case 39:
        {
            return 1;
        }
        default:
        {
           return 0;
        }
    }
}

void print_association_rule(Dataset *data, int col_idx, char *f_name)
{
    int n = data->nof_rows;
    int nof_f = 0;
    int nof_win = 0;
    int nof_f_and_win = 0;

    for (int i = 0; i < n; i++)
    {
        double feature_val = data->f_values_array[i * data->nof_cols + col_idx];
        int label = data->f_labels[i];
        if (label == 1)
        {
            nof_win++;
        }
        if (feature_val > 0.5)
        {
            nof_f++;
            if (label == 1) nof_f_and_win++;
        }
    }

    double support = (double)nof_f_and_win / n;
    double confidence = 0.0;
    if (nof_f > 0)
    {
        confidence = (double)nof_f_and_win / nof_f;
    }
    double prob_of_winning = (double)nof_win / n;
    double lift = 0.0;
    if (prob_of_winning > 0)
    {
        lift = confidence / prob_of_winning;
    }

    printf("Regula: 'Daca %s -> Atunci echipa Blue castiga'\n", f_name);
    printf("------------------------------------------------\n");
    printf(" Suport:     %.4f (%.2f%% din cazuri au si %s si Victorie)\n", support, support * 100.0, f_name);
    printf(" Incredere:  %.4f (Daca ai %s, ai %.2f%% sanse sa castigi)\n", confidence, f_name, confidence * 100.0);
    printf(" Lift:       %.4f ", lift);

    if (lift > 1.0)
    {
        printf("(> 1 => %s creste sansele de castig pentru echipa Blue)\n", f_name);
    }
    else if (lift < 1.0)
    {
        printf("(< 1 => %s scade sansele de castig pentru echipa Blue)\n", f_name);
    }
    else
    {
        printf("(= 1 => NU AFECTEAZA sansele de castig pentru echipa Blue)\n");
    }
    printf("------------------------------------------------\n");
}

Dataset* load_csv(char *filename)
{
    FILE *file = fopen(filename, "r");
    char buffer[MAX_LINE_LENGTH];
    if (!file)
    {
        printf("Eroare la deschiderea fisierului %s!\n", filename);
        exit(1);
    }

    if (!fgets(buffer, MAX_LINE_LENGTH, file))
    {
        return NULL;
    }

    int nof_commas = 0;
    for (int i=0; i<strlen(buffer); i++)
    {
        if(buffer[i] == ',')
        {
            nof_commas++;
        }
    }
    int total_nof_cols = nof_commas + 1;

    int valid_features = 0;
    for (int i = 2; i < total_nof_cols; i++)
        {
        if (is_redundant_feature(i) == 0)
        {
            valid_features++;
        }
    }

    int nof_rows = 0;
    while (fgets(buffer, MAX_LINE_LENGTH, file))
    {
        nof_rows++;
    }
    fseek(file, 0, SEEK_SET);

    Dataset *data = (Dataset*)malloc(sizeof(Dataset));
    data->nof_rows = nof_rows;
    data->nof_cols = valid_features;
    data->f_labels = (int*)malloc(nof_rows * sizeof(int));
    data->f_values_array = (double*)malloc(nof_rows * valid_features * sizeof(double));
    data->f_names = (char**)malloc(valid_features * sizeof(char*));

    if (fgets(buffer, MAX_LINE_LENGTH, file))
    {
        char *col_name = strtok(buffer, ",");
        col_name = strtok(NULL, ",");

        int name_idx = 0;
        for (int i = 2; i < total_nof_cols; i++)
        {
            col_name = strtok(NULL, ",");

            if (is_redundant_feature(i) == 0)
            {
                size_t len = strlen(col_name);
                if (len > 0 && (col_name[len-1] == '\n' || col_name[len-1] == '\r'))
                {
                    col_name[len-1] = '\0';
                }
                data->f_names[name_idx] = strdup(col_name);
                name_idx++;
            }
        }
    }

    int row_idx = 0;
    while (fgets(buffer, MAX_LINE_LENGTH, file))
    {
        char *current_f_value = strtok(buffer, ",");
        current_f_value = strtok(NULL, ",");
        data->f_labels[row_idx] = atoi(current_f_value);

        int col_idx = 0;
        for (int i = 2; i < total_nof_cols; i++)
        {
            current_f_value = strtok(NULL, ",");
            if (is_redundant_feature(i) == 0)
            {
                if(current_f_value > 0)
                {
                    data->f_values_array[row_idx * valid_features + col_idx] = atof(current_f_value);
                }
                else
                {
                    data->f_values_array[row_idx * valid_features + col_idx] = 0.0;
                }
                col_idx++;
            }
        }
        row_idx++;
    }
    fclose(file);
    printf("Dataset-ul are: %d randuri, %d features folositoare.\n", nof_rows, valid_features);

    return data;
}

double compute_gini(int pos_count, int total_count)
{
    if (total_count == 0)
    {
        return 0.0;
    }
    double p = (double)pos_count / total_count;
    double gini = 2*p*(1-p);

    return gini;
}

int partition_indices(int *row_idxs, int start_idx, int end_idx, int col_idx, double threshold, Dataset *data)
{
    int i = start_idx;
    int j = end_idx - 1;
    while (i <= j)
    {
        double val = data->f_values_array[row_idxs[i] * data->nof_cols + col_idx];
        if (val < threshold)
        {
            i++;
        }
        else
        {
            int temp = row_idxs[i];
            row_idxs[i] = row_idxs[j];
            row_idxs[j] = temp;
            j--;
        }
    }

    return i;
}

Node* build_extra_tree(int *indices, int start, int end, Dataset *data, int depth, unsigned int *seed)
{
    Node *node = (Node*)malloc(sizeof(Node));
    node->left = NULL;
    node->right = NULL;
    int count = end - start;

    int positive = 0;
    for (int i = start; i < end; i++)
    {
        if (data->f_labels[indices[i]] == 1)
        {
            positive++;
        }
    }

    node->predicted_type = positive > count / 2;

    if (depth >= MAX_DEPTH || count < MIN_SAMPLES_SPLIT || positive == 0 || positive == count)
    {
        node->is_leaf_node = 1;
        return node;
    }

    int best_feature = -1;
    double best_threshold = 0.0;
    double best_gini_gain = -1.0;
    double current_gini = compute_gini(positive, count);

    for (int i = 0; i < data->nof_cols; i++)
    {
        int feature_idx = rand_r(seed) % data->nof_cols;
        double min_val = DBL_MAX;
        double max_val = -DBL_MAX;

        for (int j = start; j < end; j++)
        {
            double val = data->f_values_array[indices[j] * data->nof_cols + feature_idx];
            if (val < min_val)
            {
                min_val = val;
            }
            if (val > max_val)
            {
                max_val = val;
            }
        }
        if (max_val - min_val < 1e-6)
        {
            continue;
        }

        double threshold = double_rand_r(min_val, max_val, seed);
        int left_count = 0, left_pos = 0;

        for (int j = start; j < end; j++)
        {
            double val = data->f_values_array[indices[j] * data->nof_cols + feature_idx];
            if (val < threshold)
            {
                left_count++;
                if (data->f_labels[indices[j]] == 1)
                {
                    left_pos++;
                }
            }
        }

        int right_count = count - left_count;
        int right_pos = positive - left_pos;
        if (left_count == 0 || right_count == 0)
        {
            continue;
        }

        double gini_left = compute_gini(left_pos, left_count);
        double gini_right = compute_gini(right_pos, right_count);

        double left_weight = (double)left_count/count;
        double right_weight = (double)right_count/count;

        double weighted_gini = left_weight*gini_left + right_weight*gini_right;
        double gain = current_gini - weighted_gini;

        if (gain > best_gini_gain)
        {
            best_gini_gain = gain;
            best_feature = feature_idx;
            best_threshold = threshold;
        }
    }

    if (best_feature == -1)
    {
        node->is_leaf_node = 1;
        return node;
    }

    node->is_leaf_node = 0;
    node->f_index = best_feature;
    node->threshold = best_threshold;

    int split_idx = partition_indices(indices, start, end, best_feature, best_threshold, data);

    node->left = build_extra_tree(indices, start, split_idx, data, depth + 1, seed);
    node->right = build_extra_tree(indices, split_idx, end, data, depth + 1, seed);

    return node;
}

void train_extra_trees(ExtraTrees *forest, Dataset *data, unsigned int *seed)
{
    forest->trees = malloc(forest->nof_trees * sizeof(Node*));

    for (int t = 0; t < forest->nof_trees; t++)
    {
        int *tree_indices = malloc(data->nof_rows * sizeof(int));
        for(int i = 0; i < data->nof_rows; i++)
        {
            tree_indices[i] = i;
        }
        forest->trees[t] = build_extra_tree(tree_indices, 0, data->nof_rows, data, 0, seed);
        free(tree_indices);
    }
}

void free_node(Node *node)
{
    if (node == NULL)
    {
        return;
    }
    if (node->is_leaf_node == 0)
    {
        free_node(node->left);
        free_node(node->right);
    }
    free(node);
}

void free_forest(ExtraTrees *forest)
{
    for (int i = 0; i < forest->nof_trees; i++)
    {
        free_node(forest->trees[i]);
    }
    free(forest->trees);
}

int predict_tree(Node *node, double *sample)
{
    if (node->is_leaf_node)
    {
        return node->predicted_type;
    }
    if (sample[node->f_index] < node->threshold)
    {
        return predict_tree(node->left, sample);
    }
    else
    {
        return predict_tree(node->right, sample);
    }
}

int predict_forest(ExtraTrees *forest, double *sample)
{
    int votes = 0;
    for (int i = 0; i < forest->nof_trees; i++)
    {
        votes = votes + predict_tree(forest->trees[i], sample);
    }
    return votes > forest->nof_trees / 2;
}

RunResult evaluate_run(int *actual_f_labels, int *predicted_f_labels, int count)
{
    RunResult res;
    res.TP = 0;
    res.TN = 0;
    res.FP = 0;
    res.FN = 0;
    res.precision = 0.0;
    res.recall = 0.0;
    res.f1_score = 0.0;
    res.specificity = 0.0;

    for (int i = 0; i < count; i++)
    {
        if (actual_f_labels[i] == 1 && predicted_f_labels[i] == 1)
        {
            res.TP++;
        }
        else if (actual_f_labels[i] == 0 && predicted_f_labels[i] == 0)
        {
            res.TN++;
        }
        else if (actual_f_labels[i] == 0 && predicted_f_labels[i] == 1)
        {
            res.FP++;
        }
        else if (actual_f_labels[i] == 1 && predicted_f_labels[i] == 0)
        {
            res.FN++;
        }
    }

    res.accuracy = (double)(res.TP + res.TN) / count;

    if (res.TP + res.FP > 0)
    {
        res.precision = (double)res.TP / (res.TP + res.FP);
    }

    if (res.TP + res.FN > 0)
    {
        res.recall = (double)res.TP / (res.TP + res.FN);
    }
    if (res.precision + res.recall > 0)
    {
        res.f1_score = 2.0 * (res.precision * res.recall) / (res.precision + res.recall);
    }
    if (res.TN + res.FP > 0)
    {
        res.specificity = (double)res.TN / (res.TN + res.FP);
    }

    return res;
}

int write_node_dot(Node *node, FILE *f, int *id_counter, char **f_names)
{
    int my_id = (*id_counter)++;

    if (node->is_leaf_node == 1)
    {
        char* color = (node->predicted_type == 1) ? "#3498db" : "#e74c3c";
        char* label = (node->predicted_type == 1) ? "Blue Wins" : "Red Wins";

        fprintf(f, "    %d [label=\"%s\", shape=box, style=filled, color=\"%s\", fontcolor=\"white\"];\n", my_id, label, color);
    }
    else
    {
        fprintf(f, "    %d [label=\"%s < %.2f\"];\n", my_id, f_names[node->f_index], node->threshold);

        int left_id = write_node_dot(node->left, f, id_counter, f_names);
        int right_id = write_node_dot(node->right, f, id_counter, f_names);

        fprintf(f, "    %d -> %d [label=\"Da\", color=\"green\"];\n", my_id, left_id);
        fprintf(f, "    %d -> %d [label=\"Nu\", color=\"red\"];\n", my_id, right_id);
    }

    return my_id;
}

int export_tree_to_dot(Node *root, char **f_names, char *filename)
{
    FILE *f = fopen(filename, "w");
    if (!f)
    {
        printf("Eroare la crearea fisierului dot!\n");
        return 0;
    }

    fprintf(f, "digraph DecisionTree {\n");
    fprintf(f, "    node [fontname=\"Arial\"];\n");

    int id_counter = 0;
    write_node_dot(root, f, &id_counter, f_names);

    fprintf(f, "}\n");
    fclose(f);

    return 1;
}

int main()
{
    int number_of_runs;
    unsigned int initial_seed;

    printf("Cate run-uri in paralel?:");
    scanf("%d", &number_of_runs);

    printf("Introdu un seed: ");
    scanf("%u", &initial_seed);

    Dataset *data = load_csv(FILENAME);

    printf("\n--- Reguli de asociere ---\n");
    print_association_rule(data, 2, "blueFirstBlood");

    RunResult *results = (RunResult*)malloc(number_of_runs * sizeof(RunResult));

    int train_nof_rows = (int)(data->nof_rows * 0.9);
    int test_nof_rows = data->nof_rows - train_nof_rows;

    double start_total_time = omp_get_wtime();

    printf("\n Se vor porni %d run-uri in paralel\n", number_of_runs);
    printf("----------------------------------------------------------------------\n");

    int generated_dot = 0;
    #pragma omp parallel for schedule(dynamic)
    for (int run_no = 0; run_no < number_of_runs; run_no++)
    {
        double run_start = omp_get_wtime();

        unsigned int local_seed = initial_seed + run_no * 123;

        int *perm = (int*)malloc(data->nof_rows * sizeof(int));
        for(int i=0; i<data->nof_rows; i++)
        {
            perm[i] = i;
        }
        for(int i=data->nof_rows-1; i > 0; i--)
        {
            int j = rand_r(&local_seed) % (i + 1);
            int temp = perm[i];
            perm[i] = perm[j];
            perm[j] = temp;
        }

        Dataset train_data;
        train_data.nof_rows = train_nof_rows;
        train_data.nof_cols = data->nof_cols;
        train_data.f_values_array = (double*)malloc(train_nof_rows * data->nof_cols * sizeof(double));
        train_data.f_labels = (int*)malloc(train_nof_rows * sizeof(int));

        for(int i=0; i<train_nof_rows; i++)
        {
            int initial_i = perm[i];
            train_data.f_labels[i] = data->f_labels[initial_i];
            memcpy(&train_data.f_values_array[i * data->nof_cols],
                   &data->f_values_array[initial_i * data->nof_cols],
                   data->nof_cols * sizeof(double));
        }

        ExtraTrees et;
        et.nof_trees = NUMBER_OF_TREES;
        train_extra_trees(&et, &train_data, &local_seed);

        int *test_actual = malloc(test_nof_rows * sizeof(int));
        int *test_predicted = malloc(test_nof_rows * sizeof(int));

        for(int i=0; i<test_nof_rows; i++)
        {
            int original_idx = perm[train_nof_rows + i];
            double *sample = &data->f_values_array[original_idx * data->nof_cols];
            test_actual[i] = data->f_labels[original_idx];
            test_predicted[i] = predict_forest(&et, sample);
        }

        results[run_no] = evaluate_run(test_actual, test_predicted, test_nof_rows);

        double run_end = omp_get_wtime();
        results[run_no].time_taken = run_end - run_start;

        #pragma omp critical
        {
            printf("[Thread %d] Run no. %d: Time=%.2fs | Acc=%.2f%% | TP=%d TN=%d FP=%d FN=%d\n",
                   omp_get_thread_num(),
                   run_no + 1,
                   results[run_no].time_taken,
                   results[run_no].accuracy * 100.0,
                   results[run_no].TP,
                   results[run_no].TN,
                   results[run_no].FP,
                   results[run_no].FN);
        }

        if (run_no == 0)
        {
            generated_dot = export_tree_to_dot(et.trees[0], data->f_names, "first_run.dot");
        }

        free_forest(&et);
        free(perm);
        free(test_actual);
        free(test_predicted);
        free(train_data.f_values_array);
        free(train_data.f_labels);
    }

    double end_total_time = omp_get_wtime();

    RunResult avg = {0};

    for (int i = 0; i < number_of_runs; i++)
    {
        avg.accuracy += results[i].accuracy;
        avg.precision += results[i].precision;
        avg.recall += results[i].recall;
        avg.f1_score += results[i].f1_score;
        avg.specificity += results[i].specificity;

        avg.TP += results[i].TP;
        avg.TN += results[i].TN;
        avg.FP += results[i].FP;
        avg.FN += results[i].FN;
    }

    avg.accuracy /= number_of_runs;
    avg.precision /= number_of_runs;
    avg.recall /= number_of_runs;
    avg.f1_score /= number_of_runs;
    avg.specificity /= number_of_runs;
    avg.TP /= number_of_runs;
    avg.TN /= number_of_runs;
    avg.FP /= number_of_runs;
    avg.FN /= number_of_runs;

    printf("\n=================================================\n");
    printf("RAPORT FINAL (Media pentru %d run-uri)\n", number_of_runs);
    printf("Timpul total executie: %.2f secunde\n", end_total_time - start_total_time);
    printf("=================================================\n");

    printf("\nMATRICEA DE CONFUZIE (MEDIE):\n");
    printf("-------------------------------------------------\n");
    printf("                 | Pred: Blue(1) | Pred: Red(0) |\n");
    printf("    Blue Win(1)  | TP: %-9d | FN: %-8d |\n", avg.TP, avg.FN);
    printf("     Red Win(0)  | FP: %-9d | TN: %-8d |\n", avg.FP, avg.TN);
    printf("-------------------------------------------------\n");

    printf("INDICATORI PERFORMANTA (MEDIE):\n");
    printf("Acuratete:     %.4f (%.2f%%)\n", avg.accuracy, avg.accuracy * 100.0);
    printf("Precizie:      %.4f\n", avg.precision);
    printf("Recall (Sens): %.4f\n", avg.recall);
    printf("Specificitate: %.4f\n", avg.specificity);
    printf("F1 Score:      %.4f\n", avg.f1_score);
    printf("=================================================\n");

    if (generated_dot == 1)
    {
        printf("Arborele a fost exportat in fisierul : %s.dot\n", FILENAME);
    }

    free(data->f_values_array);
    free(data->f_labels);
    for (int i = 0; i < data->nof_cols; i++)
    {
        free(data->f_names[i]);
    }
    free(data->f_names);
    free(data);
    free(results);

    int xx;
    scanf("%d",&xx);

    return 0;
}
