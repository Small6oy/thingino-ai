/*
 * hal_ivs_nna_pin.h: keep the T41's isp_fw_process thread on CPU0 while the NNA runs
 * (see nna_pin_isp_cpu0() in be_mxu3.c for why).
 *
 * thingino-ai's own copy, for building onna here. It has the same name and API as
 * raptor-hal's src/hal_ivs_nna_pin.h (gtxaspec/raptor-hal#21), which raptor-hal's onna
 * backend uses instead, so be_mxu3.c is the same file in both trees.
 *
 * Copyright (C) 2026 Thingino Project
 * SPDX-License-Identifier: MIT
 */
#ifndef HAL_IVS_NNA_PIN_H
#define HAL_IVS_NNA_PIN_H

#include <dirent.h>
#include <sched.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/types.h>

/* pid of the first task under proc_root whose comm is comm; 0 if none, -1 if proc_root
 * cannot be read */
static inline pid_t nna_find_comm(const char *proc_root, const char *comm)
{
	DIR *d = opendir(proc_root);
	struct dirent *e;
	pid_t pid = 0;

	if (!d)
		return -1;
	while (!pid && (e = readdir(d))) {
		char path[300], name[32] = "";
		FILE *f;

		if (e->d_name[0] < '1' || e->d_name[0] > '9')
			continue;
		if ((size_t)snprintf(path, sizeof(path), "%s/%s/comm", proc_root, e->d_name) >= sizeof(path))
			continue;
		if (!(f = fopen(path, "r")))
			continue;
		if (fgets(name, sizeof(name), f)) {
			name[strcspn(name, "\n")] = 0;
			if (!strcmp(name, comm))
				pid = (pid_t)atoi(e->d_name);
		}
		fclose(f);
	}
	closedir(d);
	return pid;
}

/* pin isp_fw_process to CPU0: its pid, 0 if there is no such thread, -1 if it cannot be moved */
static inline pid_t nna_pin_isp_core0(void)
{
	pid_t pid = nna_find_comm("/proc", "isp_fw_process");
	cpu_set_t cs;

	if (pid <= 0)
		return 0;
	CPU_ZERO(&cs);
	CPU_SET(0, &cs);
	if (sched_setaffinity(pid, sizeof(cs), &cs))
		return -1;
	return pid;
}

#endif
