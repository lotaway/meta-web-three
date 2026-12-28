package com.metawebthree.mes.application.port.out;

import java.util.Optional;

public interface WorkshopLookupPort {
    Optional<Long> findWorkshopIdByCode(String workshopCode);
}
