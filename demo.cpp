#include <cstdio>

int main(){
    unsigned int *a = new unsigned int[10];
    for(unsigned int i = 0; i < 10; i++){
        a[i] = i % 2;
    }
    unsigned long long int* p = (unsigned long long int*)a;
    printf("%llu\n", (unsigned long long)p[0]);
    printf("%llu\n", (unsigned long long)p[1]);
}