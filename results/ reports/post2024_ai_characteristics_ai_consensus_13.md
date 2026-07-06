# AI Consensus Code Samples (13)

## 1. sample_idx=35
- chars=658, lines=24, comment_ratio=0.250, id_avg_len=4.02, brace_depth=3

```c
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <limits.h>
#include <math.h>
#include <ctype.h>


int *middle_square(int seed) {
  if (seed >99 || seed < 10) return NULL;
  int *k =(int *)malloc(100 * sizeof(int));
  if(k == NULL) return NULL;
  k[0] = seed;
  int i = 1;
  for (i = 1; i<100; i++) {
    long long squared = (long long)k[i-1]*k[i-1];

    int length = (int)log10(squared) + 1;
    if (length < 4) {
      squared = squared * (long long)pow(10, (length - 2) / 2) %100;
      length = 4;
    }

    int middle_digits = (int)(squared / (long long)pow(10, (length - 2) / 2) % 100);
    k[i] = middle_digits;
  }
  return k;
}
```

## 2. sample_idx=323
- chars=1364, lines=48, comment_ratio=0.062, id_avg_len=4.30, brace_depth=3

```c
#include <stdio.h>
#include <stdlib.h>
#include "a04-testing.h"

void print_array(int *arr, int n) {
    for (int i = 0; i < n; i++) {
        printf("%d ", arr[i]);
    }
    printf("\n");
}

int main(int argc, char *argv[]) {
    if (argc != 3) {
        fprintf(stderr, "Fehler: Genau zwei Argumente erwartet!\n");
        return 1;
    }

    int n = atoi(argv[1]);
    int k = atoi(argv[2]);

    if (n < 0) {
        int *pos = NULL;
        int result = rec_contains(&pos, NULL, NULL, k);
        printf("%d\n", result);
        return 0;
    }

    int *array = (int *)malloc(n * sizeof(int));
    if (array == NULL) {
        fprintf(stderr, "Fehler: Speicherzuweisung fehlgeschlagen!\n");
        return 1;
    }

    array[0] = rand() % n;
    for (int i = 1; i < n; i++) {
        int diff = rand() % n;
        if (array[i - 1] > INT_MAX - diff) {
            fprintf(stderr, "Fehler: Überlauf bei der Berechnung des Arrays!\n");
            free(array);
            return 1;
        }
        array[i] = array[i - 1] + diff;
    }

    print_array(array, n);

    int *pos = NULL;
    int search_value = k;

    if(k>= 0 && k<n){
        search_value = array[k];
    }
    int result = rec_contains(&pos, array, array + n, search_value);
    
    printf("Suchergebnis: %d, Position: %p\n", result, (void *)pos);
    
    free(array);
    return 0;
}
```

## 3. sample_idx=439
- chars=923, lines=39, comment_ratio=0.154, id_avg_len=2.47, brace_depth=3

```c
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <limits.h>
#include <math.h>
#include <ctype.h>

int min(int a, int b, int c) {
  int m = a;
  if (b < m) m = b;
  if (c < m) m = c;
  return m;
}


int levenshtein(char* wort1, char* wort2) {
  if(wort1 == NULL && wort2== NULL) return 0;

  int len1 = strlen(wort1)+1;
  int len2 = strlen(wort2)+1;

  int** D = (int**)malloc((len1)*sizeof(int*));
  for (int i = 0; i<len1; i++) {
    D[i] = (int*)malloc((len2)*sizeof(int));
  }

  for (int i = 0; i<len1; i++) {
    D[i][0] = i;
  }
  for (int i = 0; i<len2; i++) {
    D[0][i] = i;
  }

  for(int i = 1; i<len1; i++) {
    for(int j = 1; j<len2; j++) {
      int cost = (wort1[i-1] == wort2[j-1]) ? 0 : 1;
      D[i][j] = min(D[i-1][j] +1, D[i][j-1]+1,D[i-1][j-1]+cost);
    }
  }

  int result = D[len1-1][len2-1];

  for (int i = 0; i<len1; i++) {
    free(D[i]);
  }
  free(D);

  return result;
}
```

## 4. sample_idx=536
- chars=957, lines=47, comment_ratio=0.149, id_avg_len=1.67, brace_depth=4

```c
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <limits.h>
#include <math.h>
#include <ctype.h>

#define MAX_LEN 20

int main() {
  int n, m, k, l;
  
  scanf("%d %d",&n,&m);
  int D[m][n];
  if (m>20 || n<1 || m<1) return -1;
  
  for(int i = 0; i<m; i++) {
    for(int j = 0; j<n; j++) {
      scanf("%d",&D[i][j]);
    }
  }

  scanf("%d %d",&k,&l);
  int F[l][k];
  if (l>20 || k<1 || l<1) return -1;
  
  for(int i = 0; i<l; i++) {
    for(int j = 0; j<k; j++) {
      scanf("%d",&F[i][j]);
    }
  }

  if(n != l) return -1;
  
  int result[m][k];
  for(int i = 0; i<m; i++) {
    for(int j = 0; j<k; j++) {
      result[i][j] = 0;
    }
  }
  
  
  for(int i = 0; i<m; i++) {
    for(int j = 0; j<k; j++){
      for(int p=0; p<n;p++) {
	result[i][j] += D[i][p] * F[p][j];
      }
    }
  }

  for(int i = 0; i<m; i++) {
    for(int j = 0; j<k; j++) {
      printf("%d ",result[i][j]);
    }
    printf("\n");
  }
  
  return 0;
}
```

## 5. sample_idx=815
- chars=870, lines=34, comment_ratio=0.088, id_avg_len=2.74, brace_depth=3

```c
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

int min(int a, int b, int c){
  if(a<b&a<c) return a;
  if(b<c) return b;
  return c;
}

int levenshtein(char*wort1, char*wort2){
  size_t len1 = strlen(wort1);
  size_t len2= strlen(wort2);

  int **dp = malloc((len1+1)*sizeof(int*));
  if(!dp) return -1;

  for(size_t i = 0; i<= len1; i++){
    dp[i]=malloc((len2+1)*sizeof(int));
    if(!dp[i]) return -1;
  }

  for(size_t i = 0 ; i<= len1; i++){dp[i][0] = i;}
  for(size_t j = 0; j <= len2; j++){dp[0][j]=j;}

  for(size_t i = 1; i <= len1 ; i++){
    for(size_t j = 1; j <= len2 ; j++){
      int cost = (wort1[i-1]==wort2[j-1])? 0 : 1;
      dp[i][j] = min(
		    dp[i-1][j]+1,
		    dp[i][j-1]+1,
		    dp[i-1][j-1]+cost
		    );
    }
  }

  int result = dp[len1][len2];

  for(size_t i=0; i<=len1;i++){ free(dp[i]);}
  free(dp);

  return result;
}
```

## 6. sample_idx=916
- chars=956, lines=40, comment_ratio=0.025, id_avg_len=1.90, brace_depth=4

```c
#include <stdio.h>

int main(void){
    int m, n;
    scanf("%i %i", &n, &m);

    int matrix1[m][n];
    for(int i = 0; i < m; i++){
        for(int j = 0; j < n; j++){
            scanf("%i", &matrix1[i][j]);
        }
    }

    int o, p;
    scanf("%i %i", &p, &o);

    if(n != o) return 0;
    
    int matrix2[o][p];
    for(int i = 0; i < o; i++){
        for(int j = 0; j < p; j++){
            scanf("%i", &matrix2[i][j]);
        }
    }

    int matrix3[n][p];
    for(int i = 0; i < n; i++){
        for(int j = 0; j < p; j++){
            matrix3[i][j] = 0;
        }
    }

    for(int i = 0; i < n; i++){
        for(int k = 0; k < p; k++){
            for(int j = 0; j < m; j++){
                matrix3[i][k] += matrix1[i][j] * matrix2[j][k];
            }
        }
    }

    for(int i = 0; i < n; i++){
        for(int k = 0; k < p; k++){
            printf("%i ", matrix3[i][k]);
        }
        printf("\n");
    }

    return 0;
}
```

## 7. sample_idx=1152
- chars=1058, lines=39, comment_ratio=0.051, id_avg_len=2.48, brace_depth=4

```c

#include <stdio.h>
#include <stdlib.h>
void gaussianElimination(int n, double matrix[n][n + 1]) {
    for (int i = 0; i < n; i++) {
        double pivot = matrix[i][i];
        for (int j = i; j <= n; j++) {
            matrix[i][j] /= pivot;
        }

        for (int k = i + 1; k < n; k++) {
            double factor = matrix[k][i];
            for (int j = i; j <= n; j++) {
                matrix[k][j] -= factor * matrix[i][j];
            }
        }
    }
    for (int i = n - 1; i >= 0; i--) {
        for (int k = i - 1; k >= 0; k--) {
            double factor = matrix[k][i];
            for (int j = i; j <= n; j++) {
                matrix[k][j] -= factor * matrix[i][j];
            }
        }
    }
}
int main() {
    int n;

    scanf("%d", &n);

    double matrix[n][n + 1];
    for (int i = 0; i < n; i++) {
        for (int j = 0; j <= n; j++) {
            scanf("%lf", &matrix[i][j]);
        }
    }
    gaussianElimination(n, matrix);
    for (int i = 0; i < n; i++) {
        printf("%.2f\n", matrix[i][n]);
    }
    return 0;
}
```

## 8. sample_idx=1500
- chars=951, lines=46, comment_ratio=0.087, id_avg_len=1.83, brace_depth=3

```c
#include <stdio.h>
#include <stdlib.h>
#include <ctype.h>
#include <string.h>
int isperm(int n, int *v);
int isperm(int n, int *v){
    int t[n];
    for(int i = 0; i<n; i++)
        t[i] = 0;
    for(int i = 0; i<n; i++){
        if(v[i]>n || v[i]<1){
            return 0;
        }
        else if(t[v[i]-1] == 0){
            t[v[i]-1]++;
        }
        else {return 0;};
    }
    return 1;
}
int sudokucheck(const int** s);
int sudokucheck(const int** s){
    for(int i = 0; i<9; i++){
        if(!isperm(9, s[i])){
            return 0;
        }
    }
    int v[9];
    for(int i = 0; i<9; i++){
        for(int j = 0; j<9; j++){
            v[j] = s[j][i];
        }
        if(!isperm(9, v)){
            return 0;
        }
    }
    for(int i = 0; i<9; i++){
        for(int j = 0; j<9; j++){
            v[j] = s[3*(i/3) + j/3][3*(i%3) + j%3];
        }
        if(!isperm(9, v)){
            return 0;
        }
    }
    return 1;
}
```

## 9. sample_idx=1597
- chars=574, lines=25, comment_ratio=0.440, id_avg_len=3.80, brace_depth=2

```c
#include <stdio.h>
#include <stdlib.h>

int suche(int *array, int len, int value);

int suche(int *array, int len, int value)
{
    if(array == NULL) return 0;
    if(array[len/2] == value) return 1;
    if(len == 1) return 0;

    if(value < array[len/2])
    {
        if(len % 2 == 0)
            return suche(&array[len/2], len/2, value);
        return suche(&array[len/2], len/2+1, value);
    }
    
    return suche(array, len/2, value);
}

/*
int main()
{
    int a[] = {100,80,60,50,44,20,10};
    int n = suche(a, 7, 20);
    printf("%d\n", n);
    return 0;
}
*/
```

## 10. sample_idx=1623
- chars=429, lines=22, comment_ratio=0.545, id_avg_len=2.09, brace_depth=3

```c
#include <stdio.h>
#include <stdlib.h>

void sort(int *a, int len);

void sort(int *a, int len)
{
    if(a == NULL) return;
    for(int i = 0; i < len-1; i++)
    {
        if(a[i] > a[i+1]){int temp = a[i]; a[i] = a[i+1], a[i+1] = temp;}
    }
    if(len > 1) sort(a, len-1);
}

/*
int main()
{
    int a[] = {1,3,4,5,2,0};
    sort(a, 6);
    for(int i = 0; i < 6; i++) printf("%d ", a[i]);
    printf("\n");
    return 0;
}
*/
```

## 11. sample_idx=4037
- chars=454, lines=22, comment_ratio=0.364, id_avg_len=2.06, brace_depth=3

```c
#include <stdio.h>
#include <stdlib.h>
void sort(int *a, int len){
    int temp = 0;
        if(len < 1){
            return;
        }
            for(int i=0; i<len-1; i++){
                if(a[i] > a[i+1]){
                    temp = a[i];
                    a[i] = a[i+1];
                    a[i+1] = temp;
                }
            }
            sort (a,len-1);
}
/*int main()
{
    int a[] = {1,3,4,5,2,0};
    sort(a, 6);
    return 0;
}*/
```

## 12. sample_idx=4780
- chars=800, lines=36, comment_ratio=0.056, id_avg_len=2.37, brace_depth=4

```c
#include <stdio.h>
#include <stdlib.h>

void read_matrix(int a, int b, int matrix[b][a]);

int main(void) {
	int m, n;
	scanf("%d %d", &n, &m); // m = rows, n = colums
	int m1[m][n];
	read_matrix(n, m, m1);
	
	int o, p;
	scanf("%d %d", &p, &o); // o = rows, p = colums
	int m2[o][p];
	read_matrix(o, p, m2);
	
	int result[m][p];
	for (int i = 0; i < m; i++) {
		for (int j = 0; j < p; j++) {
			int sum = 0;
			for (int k = 0; k < m; k++) {
				sum += m1[i][k] * m2[k][j];
			}
			result[i][j] = sum;
		}
	}
	for (int i = 0; i < m; i++) {
		for (int j = 0; j < p; j++) {
			printf("%d ", result[i][j]);
		}
		printf("\n");
	}
}

void read_matrix(int rows, int cols, int matrix[rows][cols]) {
	for (int i = 0; i < rows; i++) {
		for (int j = 0; j < cols; j++) {
			scanf("%d", &matrix[i][j]);
		}
	}
}
```

## 13. sample_idx=4806
- chars=729, lines=34, comment_ratio=0.029, id_avg_len=2.46, brace_depth=4

```c
#include <stdio.h>

void selectionsort (unsigned int n, int a[]){
    for(int i = 0; i < n; i++){
        int min_index = i;
        for(int j = i + 1; j < n; j++){
            if(a[j] < a[min_index]){
                min_index = j;
            }
        }
        int temp = a[i];
        a[i] = a[min_index];
        a[min_index] = temp;
    }    
}

int main (void){
    unsigned int n;
    scanf("%u", &n);
    if(n == 0){
        return -1;
    }
    int a[n];
    for(int i = 0; i < n; i++){
        scanf("%d", &a[i]);
    }
    for(int i = 0; i < n; i++){
        printf("%d ", a[i]);
    }
    printf("\n");
    selectionsort(n, a);
    for(int i = 0; i < n; i++){
        printf("%d ", a[i]);
    }
    printf("\n");

}
```

