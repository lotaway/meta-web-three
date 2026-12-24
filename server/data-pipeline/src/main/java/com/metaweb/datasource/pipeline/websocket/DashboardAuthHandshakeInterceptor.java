package com.metaweb.datasource.pipeline.websocket;

import com.metawebthree.common.utils.InternalTokenUtil;
import com.metawebthree.common.websocket.GatewayAuthenticatedHandshakeInterceptor;

public class DashboardAuthHandshakeInterceptor extends GatewayAuthenticatedHandshakeInterceptor {

    public DashboardAuthHandshakeInterceptor(InternalTokenUtil internalTokenUtil) {
        super(internalTokenUtil);
    }
}
