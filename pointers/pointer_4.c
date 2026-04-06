#include<stdio.h>

int main(){
	int arr[] = {40999,2999,3,4};
//	char* p = (char*) arr;
	int *p = arr;
	printf("%d,%d \n", *p, *(p +1));
	printf("%d, %d \n", arr[0], arr[1]);
}
