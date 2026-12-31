package com.metawebthree.groupbuying.domain.ports;

import com.metawebthree.common.generated.rpc.ProductDetailProto;

public interface CatalogPort {
    ProductDetailProto getProductById(Long productId);
}
