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
sp panel_local[n=K*H];
sp panel_sum[n=(K+NRX)*T];
sp accum[n=(L+1)*T];
u32 stats[n=8];
u16 clocks[n=9];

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

// Only PE (0,0) consumes Direct Link input. Distribute the frame's FP32
// scale over the existing first column and then each compute row.
function frame_scale(xp x, xp y) -> sp {
    sp scale = 0.0;
    if (x == 0) {
        if (y == 0) scale <- host_in[];
        else scale <- yp[];
        if (y < R-1) yp[] <- scale;
        rb[] <- scale;
    } else scale <- rb[];
    return scale;
}

// The final projection is replicated across a row. Compare all words before
// eliding duplicate replicas from the serialized Direct Link result.
function panel_difference(xp x) -> u32 {
    u32 difference = 0;
    i in [0,K*T) {
        u32 local = bitcast(u32,panel_sum[i]);
        if (x == 0) rb[] <- local;
        else {
            u32 from_root;
            from_root <- rb[];
            difference = difference | (local ^ from_root);
        }
    }
    return difference;
}
// Render one branch per output socket, so streaming loops have a fixed route.
function stream_rr(xp x, xp y, xp trial, u32 difference) {
    xp words = 3+9+8+L*H+L*O+1;
    rr[] <- (u32)trial;
    rr[] <- (u32)x;
    rr[] <- (u32)y;
    i in [0,9) rr[] <- (u32)clocks[i];
    i in [0,8) rr[] <- stats[i];
    i in [0,L*H) rr[] <- pre[i];
    i in [0,L*O) rr[] <- logits[i];
    rr[] <- difference;
    if (x == 0) { i in [0,K*T) rr[] <- panel_sum[i]; }
    c in [x+1,C) {
        i in [0,words) rr[] <- (u32)rr[];
    }
}

// Render one branch per output socket, so streaming loops have a fixed route.
function stream_yp(xp x, xp y, xp trial, u32 difference) {
    xp words = 3+9+8+L*H+L*O+1;
    yp[] <- (u32)trial;
    yp[] <- (u32)x;
    yp[] <- (u32)y;
    i in [0,9) yp[] <- (u32)clocks[i];
    i in [0,8) yp[] <- stats[i];
    i in [0,L*H) yp[] <- pre[i];
    i in [0,L*O) yp[] <- logits[i];
    yp[] <- difference;
    if (x == 0) { i in [0,K*T) yp[] <- panel_sum[i]; }
    c in [x+1,C) {
        i in [0,words) yp[] <- (u32)rr[];
    }
}

// Render one branch per output socket, so streaming loops have a fixed route.
function stream_host_out(xp x, xp y, xp trial, u32 difference) {
    xp words = 3+9+8+L*H+L*O+1;
    host_out[] <- (u32)trial;
    host_out[] <- (u32)x;
    host_out[] <- (u32)y;
    i in [0,9) host_out[] <- (u32)clocks[i];
    i in [0,8) host_out[] <- stats[i];
    i in [0,L*H) host_out[] <- pre[i];
    i in [0,L*O) host_out[] <- logits[i];
    host_out[] <- difference;
    if (x == 0) { i in [0,K*T) host_out[] <- panel_sum[i]; }
    c in [x+1,C) {
        i in [0,words) host_out[] <- (u32)rr[];
    }
}

// Render one branch per output socket, so streaming loops have a fixed route.
function stream_ym(xp x, xp y, xp trial, u32 difference) {
    xp words = 3+9+8+L*H+L*O+1;
    ym[] <- (u32)trial;
    ym[] <- (u32)x;
    ym[] <- (u32)y;
    i in [0,9) ym[] <- (u32)clocks[i];
    i in [0,8) ym[] <- stats[i];
    i in [0,L*H) ym[] <- pre[i];
    i in [0,L*O) ym[] <- logits[i];
    ym[] <- difference;
    if (x == 0) { i in [0,K*T) ym[] <- panel_sum[i]; }
    c in [x+1,C) {
        i in [0,words) ym[] <- (u32)rr[];
    }
}

function readout(xp x, xp y, xp trial) {
    u32 difference = panel_difference(x);
    xp row_words = C*(21+L*(H+O))+K*T;
    if (x > 0) stream_rr(x,y,trial,difference);
    else if (y == 0) stream_yp(x,y,trial,difference);
    else if (y == 1) {
        i in [0,row_words) host_out[] <- (u32)yp[];
        stream_host_out(x,y,trial,difference);
        r in [2,R) { i in [0,row_words) host_out[] <- (u32)ym[]; }
    } else {
        stream_ym(x,y,trial,difference);
        r in [y+1,R) { i in [0,row_words) ym[] <- (u32)ym[]; }
    }
}

// One word per PE in row-major order, sent before the diagnostic stream.
// West port (0,1) receives row 0 from yp and rows 2..R-1 from ym.
function completion(xp x, xp y, xp epoch) {
    u32 word = (u32)((epoch*R+y)*C+x);
    if (x > 0) {
        rr[] <- word;
        i in [x+1,C) rr[] <- (u32)rr[];
    } else if (y == 0) {
        yp[] <- word;
        i in [1,C) yp[] <- (u32)rr[];
    } else if (y == 1) {
        i in [0,C) host_out[] <- (u32)yp[];
        host_out[] <- word;
        i in [1,C) host_out[] <- (u32)rr[];
        r in [2,R) { i in [0,C) host_out[] <- (u32)ym[]; }
    } else {
        ym[] <- word;
        i in [1,C) ym[] <- (u32)rr[];
        r in [y+1,R) { i in [0,C) ym[] <- (u32)ym[]; }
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
    completion(px,py,0);
    while (iteration < 6) {
        sp command = frame_scale(px,py);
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
            if (phase == 0) clock_read(3);
            phase = phase + 1;
            lane = 0;
        }
        clock_read(6);
        stats[0] = 0x600d;
        xp completed = iteration+1;
        if (command != (sp)completed) completed = 0;
        barrier(px,py);
        completion(px,py,completed);
        sp diagnostic = frame_scale(px,py);
        if (diagnostic != 1.0) completed = 0;
        barrier(px,py);
        readout(px,py,completed);
        barrier(px,py);
        iteration = iteration+1;
    }
}
