package com.metawebthree.digitaltwin.interfaces.websocket;

import com.metawebthree.common.utils.InternalTokenUtil;
import com.metawebthree.common.websocket.GatewayAuthenticatedHandshakeInterceptor;

public class DigitalTwinAuthHandshakeInterceptor extends GatewayAuthenticatedHandshakeInterceptor {

    public DigitalTwinAuthHandshakeInterceptor(InternalTokenUtil internalTokenUtil) {
        super(internalTokenUtil);
    }
}
