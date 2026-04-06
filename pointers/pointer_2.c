#include<stdio.h>
int main(){
	char buffer[10];
	int *p = (int *)(buffer +1 );
	*p = 10;

	printf("%d", *p);

}
