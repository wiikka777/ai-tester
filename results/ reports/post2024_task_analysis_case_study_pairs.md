# Case Study: AI vs Human (Same Task)

## Pair 1 - taskid=44
- AI sample: idx=4747, ai_probability=1.0000
- Human sample: idx=2835, ai_probability=0.2335

### Predicted AI Code
```c
#include <stdio.h>
#include <string.h>
#include <limits.h>
#include <float.h>

int main(){
    //int n;
    //scanf("%d",&n);
    //for(int i=n;i>0;i--){
    //    printf("%d ",i);
    //}
    /*if(n%2==0){
        printf("%s","gerade");
        return 0;
    }
    printf("%s","ungerade");
    return 0;*/

    /*char s[] = "ABCDEFGHIJKLMNOPQRSTUVWXYZ[\\]^_'abcdefghijklmnopqrstuvwxyz";

    int i=0;
    while(s[i]){
        //printf("T");
        if(s[i] <= 'z' || s[i] >= 'A'){
            printf("%c",s[i]);
        }
        i++;
    }*/

    //CHAR_MIN, CHAR_MAX, INT_MIN, INT_MAX, FLT_MIN, FLT_MAX, DBL_MIN und DBL_MAX
    printf("%c",CHAR_MIN);
    printf("%c",CHAR_MAX);
    printf("%d",INT_MIN);
    printf("%d",INT_MAX);
    printf("%f",FLT_MIN);
    printf("%f",FLT_MAX);
    printf("%lf",DBL_MIN);
    printf("%lf",DBL_MAX);
}
```

### Predicted Human Code
```c
#include <stdio.h>
#include <stdlib.h>
#include <limits.h>
#include <float.h>
/*
CHAR_MIN: -128
CHAR_MAX: 127
INT_MIN: -2147483648
INT_MAX: 2147483647
FLT_MIN: 0.000000
FLT_MAX: 340282346638528859811704183484516925440.000000
DBL_MIN: 0.000000
DBL_MAX: 179769313486231570814527423731704356798070567525844996598917476803157260780028538760589558632766878171540458953514382464234321326889464182768467546703537516986049910576551282076245490090389328944075868508455133942304583236903222948165808559332123348274797826204144723168738177180919299881250404026184124858368.000000

*/

int main(){
    printf("CHAR_MIN: %d\n", CHAR_MIN);
    
    printf("CHAR_MAX: %d\n", CHAR_MAX);
    printf("INT_MIN: %i\n", INT_MIN);
    printf("INT_MAX: %i\n", INT_MAX);
    printf("FLT_MIN: %f\n", FLT_MIN);
    printf("FLT_MAX: %f\n", FLT_MAX);
    printf("DBL_MIN: %f\n", DBL_MIN);
    printf("DBL_MAX: %f\n", DBL_MAX);
    return 0;
    
}
```

## Pair 2 - taskid=503
- AI sample: idx=1618, ai_probability=1.0000
- Human sample: idx=4198, ai_probability=0.2441

### Predicted AI Code
```c
#include <stdio.h>
int main()
{
    int n, k;
    scanf("%d %d", &n, &k);
    int initial[n]; 
    int joseph[n];
    int i=0, j=0, ind=0;
    while (i<n)
    {
        initial[i]=i+1;
        i++;
    }
    i=0;
    while (i<n)
    {
        j=0;
        while (j<k)
        {
            if (ind==n-1)
            {
                ind=-1;
            }
            ind++;
            if(initial[ind]!=0)
            {
                j++;
            }
        }
        initial[ind]=0;
        joseph[ind]=i+1;

        i++;
    }
    i=1;
    while (i<n)
    {
        printf("%d ",joseph[i]);
        i++;
    }
    printf("%d ",joseph[0]);
    return 0;

    
    
}
```

### Predicted Human Code
```c
#include <stdio.h>

/*
Das Josephus-Problem kann hier auf Wikipedia nachgelesen werden.

Die Josephus-Permutation der Zahlen 1,...,n für eine Schrittweite k ist die Permutation, 
die nach folgendem Schema berechnet wird:

Stellen Sie sich die Zahlen aufsteigend in einem Kreis angeordnet vor. 
D.h. man beginnt bei 1 zu zählen und wenn man bei n angekommen ist macht man wieder vorne bei 1 weiter. 
Das ist die ursprüngliche Permutation.
Man beginnt vom Anfang k Schritte zu gehen und entfernt das gefundene Element.
In der entstehenden Josephus-Permutation wird an dem Index, wo in der ursprünglichen Permutation das Element stand, 
die aktuelle Rundenzahl eingetragen.
Die Rundenzahl ist die Anzahl der bereits entfernten Elemente.
Von dem zu letzt entfernten Element aus geht man wieder k Schritte.
Bereits entfernte Elemente sollen bei den Schritten nicht mitgezählt werden.
Man geht solange durch den Kreis bis jedes Element der ursprünglichen Liste entfernt wurde.
Beispiel

Für n = 4 und k = 3 sieht die Entstehung der Josephus Permutation so aus:

Init       1         2         3         4        Rundenzahl
[1 2 3 4] [1 2 x 4] [1 x   4] [1     x] [x      ] ursprüngliche Permutation
[       ] [    1  ] [  2 1  ] [  2 1 3] [4 2 1 3] Josephus-Permutation
Schreiben Sie eine Programm, das zwei Zahlen n > 0 und k > 0 einliest und daraus die 
Josephus Permutation für die Zahlen 1,...,n mit einer Schrittweite k ausgibt.*/

int main(){
    //get input
    int n, k, j=0, r=1;
    scanf("%d%d", &n, &k);

    //build arrays 
    int init[n], res[n];
    for(int i=0; i<n; i++){init[i]=i+1;res[i]=0;}

    //iterate over array
    while(r<=n){

        for(int i=0; i<n; i++){
            if(init[i]!=-1){j++;} //increase count j only if element at i isn't removed (flag -1)
            if(j==k){             //k-th element reached
                init[i] = -1;     //flag for removed element
                res[i] = r;
                r++;              //increase number of rounds
                j = 0;            //set iter var to 0
            }
        }

        /*
        printf("r:%d\n", r);
        printf("init:");
        for(int i=0; i<n; i++){printf("%d ",init[i]);}
        printf("\n");
        printf("res:  ");
        for(int i=0; i<n; i++){printf("%d ",res[i]);}
        printf("\n");
        */
    }

    //output result
    for(int i=0; i<n; i++){
        printf("%d ", res[i]);
    }

    return 0;

}
```

