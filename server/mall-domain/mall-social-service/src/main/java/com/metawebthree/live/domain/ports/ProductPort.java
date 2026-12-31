package com.metawebthree.live.domain.ports;

import com.metawebthree.common.generated.rpc.ProductDetailProto;

public interface ProductPort {
    ProductDetailProto getProductById(Long productId);
}
