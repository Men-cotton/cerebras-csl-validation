// Two-layer E236 GCN with column-local endpoint delivery.
// Row reduction and broadcast assemble the projected features. Each remote
// destination receives the distinct source vectors used by its edge list.
// Contiguous destination slots can share a packet; source group and occurrence
// order are preserved when the destination accumulates its edges.
import arch_hdr;

xp param C;
xp param R;
xp param K;
xp param L;
xp param FW;
xp param H;
xp param O;
xp param T;
xp param MX;
xp param MG;
xp param NRX;
xp param NSEND;
xp param NPLAN;
xp param ENV;
xp param TRIM;
socket mp;
xp param ITER;
xp param X0 = 0;
xp param Y0 = 0;

xp param CALLS;
xp param REPLICA;
xp param IN_ROW;
xp param OUT_ROW;
xp param HAS_PREV;
xp param HAS_NEXT;
socket window_start;
socket prev_done;
socket next_done;
socket host_in;
socket host_out;
socket rr;                  // receive right, send left
socket rb;                  // left-root row broadcast
socket yp;                  // send to y+1, receive from y-1
socket ym;                  // send to y-1, receive from y+1

u16 x_ptr[n=K+1];
u16 x_col[n=MX];
sp x_val[n=MX];
sp w0[n=FW*H];
sp w1[n=H*O];
u16 edge_ptr[n=L+2];
u16 split_control[n=2];
u32 split_words[n=2];
u16 edge_src[n=MG];
sp edge_weight[n=MG];
u16 slots[n=L];
u16 counts[n=6];
u16 send_slot[n=NSEND];
u32 packet_header[n=2*NPLAN];
u32 packet_tag[n=2*NPLAN];
u16 packet_offset[n=2*NPLAN];
u16 packet_count[n=2*NPLAN];
u32 envelope[n=ENV];
u32 traffic[n=4];
sp pre[n=L*H];
sp logits[n=L*O];
u16 vertex_ids[n=L];
u32 retained[n=CALLS*L*(O+1)];
sp panel_local[n=K*H];
sp panel_sum[n=(K+NRX)*T];
sp accum[n=(L+1)*T];
u32 stats[n=8];
u16 clocks[n=6];
u16 row_id[1] address(0x7c45);
u16 col_id[1] address(0x7c46);
u16 tsc[3] address(CE_TSC_ADDR);
u16 tsc_control[1] address(CE_PERF_CNTR_CTRL_ADDR);

function clock_read(xp offset) {
    // Low-word-first read latches the remaining 48-bit timestamp words.
    clocks[offset] = tsc[0];
    clocks[offset+1] = tsc[1];
    clocks[offset+2] = tsc[2];
}

function barrier(xp x, xp y) {
    // Two-dimensional reduction/broadcast, outside measured GCN intervals.
    sp token = 0.0;
    if (x < C-1) token = rr[];
    if (x > 0) rr[] <- token;
    if (x == 0) rb[] <- token;
    else token = rb[];
    if (y < R-1) token = ym[];
    if (y > 0) ym[] <- token;
    if (y == 0) yp[] <- token;
    else {
        token = yp[];
        if (y < R-1) yp[] <- token;
    }
}

function row_collective(xp x, xp phase, xp lane) {
    if (phase == 0) {
        if (x == C-1) {
            v in [0,K) {
                i in [0,T) rr[] <- panel_local[v*H+lane+i];
            }
        } else if (x > 0) {
            v in [0,K) {
                i in [0,T) rr[] <- rr[]+panel_local[v*H+lane+i];
            }
        } else {
            v in [0,K) {
                i in [0,T) panel_sum[v*T+i] <- rr[]+panel_local[v*H+lane+i];
            }
        }
    } else {
        if (x == C-1) {
            i in [0, K*T) rr[] <- panel_local[i];
        } else if (x > 0) {
            i in [0, K*T) rr[] <- rr[] + panel_local[i];
        } else {
            i in [0, K*T) panel_sum[i] <- rr[] + panel_local[i];
        }
    }
    stats[1] = stats[1] + 1;
    if (x == 0) {
        i in [0, K*T) rb[] <- panel_sum[i];
    } else {
        i in [0, K*T) panel_sum[i] <- rb[];
    }
    stats[2] = stats[2] + 1;
}

// The first K slots retain the local row result; remote vectors follow.
function exchange(xp x, xp y, xp active) {
    xp width = T;
    xp stage = 0;
    if (active < T) {
        stage = 1;
        if (TRIM == 1) width = active;
    }
    xp sent = counts[stage];
    xp received = counts[2+stage];
    xp total = counts[4+stage];
    xp cursor = 0;
    j in [0,sent) {
        xp at = stage*NPLAN+j;
        xp offset = packet_offset[at];
        xp num = packet_count[at];
        envelope[cursor] = packet_header[at];
        envelope[cursor+1] = packet_tag[at];
        cursor = cursor+2;
        v in [0,num) {
            xp src = send_slot[offset+v]*T;
            i in [0,width) envelope[cursor+i] <- bitcast(u32,panel_sum[src+i]);
            cursor = cursor+width;
        }
    }
    barrier(x,y);
    parallel {
        { if (sent > 0) {
            i in [0,total) mp[] <- envelope[i];
        } }
        { if (received > 0) {
            j in [0,received) {
                u32 header;
                u32 tag;
                header <- mp[];
                tag <- mp[];
                xp dst = (K+(xp)(tag & 0xffff))*T;
                xp num = (xp)(tag >> 16);
                v in [0,num) {
                    i in [0,width) panel_sum[dst+i] <- mp[];
                    dst = dst+T;
                }
                traffic[3] = traffic[3]+(u32)(2+num*width);
            }
        } }
    }
    traffic[0] = traffic[0]+(u32)sent;
    traffic[1] = traffic[1]+(u32)received;
    traffic[2] = traffic[2]+(u32)cursor;
    stats[3] = stats[3]+(u32)received;
}

// Host sockets terminate on the first column at connector-selected local rows.
// Each request travels down/up that column and across the existing row trees.
function receive_command(xp x, xp y) -> u32 {
    u32 cmd;
    if (x == 0) {
        if (y == IN_ROW) cmd <- host_in[];
        else if (y > IN_ROW) cmd <- yp[];
        else cmd <- ym[];
        if (y >= IN_ROW && y < R-1) yp[] <- cmd;
        if (y <= IN_ROW && y > 0) ym[] <- cmd;
        rb[] <- cmd;
    } else cmd <- rb[];
    return cmd;
}

// Reduce all local completions to the leftmost PE of each row, then to the
// representative at OUT_ROW. Every contribution follows its final logit store.
u16 window_time[n=6];

function stamp_window(xp offset) {
    window_time[offset] = tsc[0];
    window_time[offset+1] = tsc[1];
    window_time[offset+2] = tsc[2];
}

// The host arms the origin after all startup tokens arrived.
// A multicast visits the representative of each region exactly once.
function start_window(xp x, xp y) -> u32 {
    u32 token = 0;
    if (HAS_PREV == 0) token = receive_command(x,y);
    if (x == 0) {
        if (y == OUT_ROW) {
            if (HAS_PREV == 0) {
                stamp_window(0);
                if (HAS_NEXT != 0) window_start[] <- token;
            } else token <- window_start[];
        } else if (y > OUT_ROW) token <- yp[];
        else token <- ym[];
        if (y >= OUT_ROW && y < R-1) yp[] <- token;
        if (y <= OUT_ROW && y > 0) ym[] <- token;
        rb[] <- token;
    } else token <- rb[];
    return token;
}

function notify(xp x, xp y, u32 epoch, u32 count) {
    if (x < C-1) count = count + (u32)rr[];
    if (x > 0) rr[] <- count;
    else {
        if (y > 0 && y <= OUT_ROW) count = count + (u32)yp[];
        if (y < R-1 && y >= OUT_ROW) count = count + (u32)ym[];
        if (y < OUT_ROW) yp[] <- count;
        else if (y > OUT_ROW) ym[] <- count;
        else {
            u32 word = 0xffffffff;
            if (count == (u32)(C*R)) word = (((u32)REPLICA)<<16) | epoch;
            // A Direct Link output transfer contains an even number of wavelets.
            if (epoch == 0) {
                host_out[] <- word;
                host_out[] <- count;
            } else {
                u32 valid = 0;
                if (count == (u32)(C*R)) valid = 1;
                if (HAS_NEXT != 0) {
                    u32 rest;
                    rest <- next_done[];
                    valid = valid + rest;
                }
                if (HAS_PREV != 0) prev_done[] <- valid;
                else {
                    stamp_window(3);
                    host_out[] <- epoch;
                    host_out[] <- valid;
                    i in [0,6) host_out[] <- (u32)window_time[i];
                }
            }
        }
    }
}

// Write full diagnostics after the timed requests. Each row and then all rows
// reach the host in local row-major order, irrespective of the connector row.
function read_logits(xp x, xp y) {
    xp words = CALLS*L*(O+1);
    if (x > 0) {
        i in [0,words) rr[] <- retained[i];
        c in [x+1,C) { i in [0,words) rr[] <- (u32)rr[]; }
    } else if (y < OUT_ROW) {
        r in [0,y) { c in [0,C) { i in [0,words) yp[] <- (u32)yp[]; } }
        i in [0,words) yp[] <- retained[i];
        c in [1,C) { i in [0,words) yp[] <- (u32)rr[]; }
    } else if (y > OUT_ROW) {
        i in [0,words) ym[] <- retained[i];
        c in [1,C) { i in [0,words) ym[] <- (u32)rr[]; }
        r in [y+1,R) { c in [0,C) { i in [0,words) ym[] <- (u32)ym[]; } }
    } else {
        r in [0,y) { c in [0,C) { i in [0,words) host_out[] <- (u32)yp[]; } }
        i in [0,words) host_out[] <- retained[i];
        c in [1,C) { i in [0,words) host_out[] <- (u32)rr[]; }
        r in [y+1,R) { c in [0,C) { i in [0,words) host_out[] <- (u32)ym[]; } }
    }
}

main {
    // Normalize the physical application origin before any measured interval.
    xp px = col_id[0] - X0;
    xp py = row_id[0] - Y0;
    tsc_control[0] = tsc_control[0] | 4;
    i in [0,4) traffic[i] <- 0;
    i in [0,2) split_words[i] <- 0;
    xp iteration = 0;
    notify(px,py,(u32)0,(u32)1);
    u32 command = start_window(px,py);
    while (iteration < CALLS) {
        u16 request = (u16)(command >> 16) + (u16)(REPLICA*CALLS+iteration);
        i in [0, 8) stats[i] <- 0;
        i in [0, L*H) pre[i] <- 0.0;
        i in [0, L*O) logits[i] <- 0.0;
        barrier(px, py);
        xp phase = 0;
        xp lane = 0;
        clock_read(0);
        stats[4] = (u32)(x_ptr[K]*H);
        while (phase < 2) {
            xp width = H;
            if (phase == 1) width = O;
            while (lane < width) {
                xp active = T;
                if (lane + T > width) active = width - lane;
                if (phase == 1) i in [0, K*T) panel_local[i] <- 0.0;
                i in [0, K*T) panel_sum[i] <- 0.0;
                i in [0, L*T) accum[i] <- 0.0;
                if (split_control[0] == 2) i in [0,T) accum[L*T+i] <- 0.0;
                if (phase == 0) {
                    if (lane == 0) {
                        vertex in [0,K) {
                            xp e = x_ptr[vertex];
                            xp stop = x_ptr[vertex+1];
                            xp dst = vertex*H;
                            i in [0,H) panel_local[dst+i] <- 0.0;
                            while (e < stop) {
                                xp w = x_col[e]*H;
                                sp val = x_val[e];
                                xp feature = x_col[e]*C+px;
                                if ((feature & 31) < 16) {
                                    if (((request >> (feature & 15)) & 1) == 1) val = val+val;
                                }
                                i in [0,H) panel_local[dst+i] <+- w0[w+i]*val;
                                e = e+1;
                            }
                        }
                    }
                } else {
                    xp v = 0;
                    while (v < L) {
                        if (slots[v] != 65535) {
                            stats[6] = stats[6]+(u32)(H*active);
                            xp dst_base = slots[v]*T;
                            xp h = 0;
                            while (h < H) {
                                sp value = pre[v*H+h];
                                if (value > 0.0) {
                                    xp src_base = h*O+lane;
                                    i in [0, active) panel_local[dst_base+i] <+- w1[src_base+i] * value;
                                }
                                h = h + 1;
                            }
                        }
                        v = v + 1;
                    }
                }
                row_collective(px,phase,lane);
                exchange(px,py,active);
                xp vertices = L;
                if (split_control[0] == 2) vertices = L+1;
                stats[5] = stats[5]+(u32)((edge_ptr[vertices]-edge_ptr[0])*active);
                vertex in [0,vertices) {
                    xp dst_base = vertex*T;
                    xp e = edge_ptr[vertex];
                    xp stop = edge_ptr[vertex+1];
                    while (e < stop) {
                        xp src_base = edge_src[e]*T;
                        sp weight = edge_weight[e];
                        i in [0,active) accum[dst_base+i] <+- panel_sum[src_base+i]*weight;
                        e = e+1;
                    }
                }
                if (split_control[0] == 2) {
                    i in [0,active) rr[] <- accum[L*T+i];
                    split_words[0] = split_words[0]+(u32)active;
                } else if (split_control[0] == 3) {
                    i in [0,active) rr[] <- rr[];
                    split_words[0] = split_words[0]+(u32)active;
                    split_words[1] = split_words[1]+(u32)active;
                } else if (split_control[0] == 1) {
                    xp slot = (xp)split_control[1]*T;
                    i in [0,active) accum[slot+i] <+- rr[];
                    split_words[1] = split_words[1]+(u32)active;
                }
                xp v = 0;
                while (v < L) {
                    if (phase == 0) {
                        i in [0, active) pre[v*H+lane+i] <- accum[v*T+i];
                    } else {
                        i in [0, active) logits[v*O+lane+i] <- accum[v*T+i];
                    }
                    v = v + 1;
                }
                stats[7] = stats[7] + 1;
                lane = lane + T;
            }
            phase = phase + 1;
            lane = 0;
        }
        clock_read(3);
        v in [0,L) {
            xp at = (iteration*L+v)*(O+1);
            u32 key = 0xffffffff;
            if (vertex_ids[v] != 65535) {
                u16 low = ((request & 15) << 12) | vertex_ids[v];
                key = (((u32)(request >> 4)) << 16) | (u32)low;
            }
            retained[at] = key;
            i in [0,O) retained[at+1+i] = bitcast(u32,logits[v*O+i]);
        }
        iteration = iteration+1;
    }
    u32 vote = 0;
    if (command == 1 || command == 0x00100001 || command == 0x00200001 || command == 0x00300001) vote = 1;
    notify(px,py,(u32)1,vote);
    u32 release = receive_command(px,py);
    if (release == 0xfffffffe) read_logits(px,py);
}
