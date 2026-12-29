#include <stdio.h>
#include "nfunc.h"
int main(void) {
    const double body[6] = {1., .30, .15, .80, 1., .15};
    nf_force_result threshold = nf_critical_force_checked(body);
    nf_force_result plan = nf_plan_checked(body, .15);
    if (!threshold.valid || !plan.valid) {
        puts("No valid simulated candidate");
        return 1;
    }
    printf("Predicted tipping boundary: %.6f N\n", threshold.force);
    printf("Candidate force: %.6f N\n", plan.force);
    return 0;
}
